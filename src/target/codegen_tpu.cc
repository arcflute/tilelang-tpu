/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file target/codegen_tpu.cc
 * \brief TileLang TPU source generation and programming-model dispatch.
 */

#include "codegen_tpu.h"
#include <tvm/arith/analyzer.h>
#include <tvm/runtime/registry.h>
#include <tvm/tir/index_map.h>
#include <tvm/tir/op.h>
#include <tvm/tir/stmt_functor.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <functional>
#include <exception>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "../op/builtin.h"
#include "../op/bulk_copy.h"
#include "../op/gemm.h"
#include "tpuv7_lmem.h"
#include <set>
#include <stdexcept>

namespace tvm {
namespace codegen {

CodeGenTileLangTPU::CodeGenTileLangTPU(std::string target_chip,
                                       std::string target_programming_model)
    : target_chip_(std::move(target_chip)),
      target_programming_model_(std::move(target_programming_model)) {
  restrict_keyword_ = "global_addr_t";
}

void CodeGenTileLangTPU::RecordRVEvent(Map<String, String> event) {
  if (!rv_explain_) return;
  event.Set("task_id", rv_task_id_);
  event.Set("function", rv_function_);
  rv_events_.push_back(event);
}

void CodeGenTileLangTPU::EnableRVDraft(const Array<Map<String, String>>& events) {
  ICHECK_EQ(target_programming_model_, "rv");
  // Public-plan lowering currently admits only configure/issue/wait groups,
  // with original-order Copy and one wait per group. No scheduling here.
  ICHECK_GE(events.size(), 6U);
  const bool tail_elided = std::string(events[2].at("rule")) == "rvt-model-loop-tail-elision-v1";
  const bool loop = tail_elided || events.size() != 6U;
  if (loop) {
    ICHECK_GE(events.size(), tail_elided ? 6U : 7U);
    ICHECK_LE(events.size(), tail_elided ? 48U : 49U);
    ICHECK_EQ(events.size() % 6, tail_elided ? 0U : 1U);
    ICHECK_EQ(std::string(events.back().at("kind")), "wait");
  }
  for (size_t i = 0; i < events.size(); ++i) {
    const auto& e = events[i];
    const std::string kind = e.at("kind");
    ICHECK_EQ(kind, loop && !tail_elided && i + 1 == events.size() ? "wait" :
                       i % 3 == 0 ? "configure" : i % 3 == 1 ? "issue" : "wait");
    if (loop && kind != "wait") {
      ICHECK_EQ(std::string(e.at("iteration")), std::to_string(i / 6));
      ICHECK_EQ(std::string(e.at("origin")), std::string(events[i % 6].at("origin")));
      ICHECK_EQ(std::string(e.at("task")), std::string(events[(i / 3) * 3].at("task")));
    }
    if (kind == "wait") {
      if (loop) ICHECK_EQ(std::string(e.at("rule")), tail_elided ?
                        "rvt-model-loop-tail-elision-v1" : "rvt-model-loop-copy-v1");
      if (loop || std::string(e.at("rule")) == "rvt-model-serial-copy-v1") {
        // Separate experimental format, not a hardware completion contract.
        ICHECK_EQ(std::string(e.at("tag")), "3735928559");
        ICHECK_EQ(std::string(e.at("engine")), "0");
      } else {
        ICHECK_EQ(std::string(e.at("rule")), "rvt-global-unbound-v1");
        ICHECK_EQ(std::string(e.at("tag")), "TILELANG_RV_UNBOUND_TAG_" + std::to_string(i / 3));
        ICHECK_EQ(std::string(e.at("engine")), "TILELANG_RV_UNBOUND_ENGINE_" + std::to_string(i / 3));
      }
      ICHECK_EQ(std::string(e.at("rule")), std::string(events[2].at("rule")));
    }
  }
  rv_draft_ = true;
  rv_draft_events_ = events;
  EnableRVExplain();
}

// Malformed shadow descriptions are input errors, not fatal compiler bugs.
// Keep them on a recoverable std::exception path (no fatal backtrace capture).
#define RV_SHADOW_REQUIRE(condition) \
  do { if (!(condition)) throw std::invalid_argument("invalid RV shadow input: " #condition); } while (false)
#define RV_SHADOW_REQUIRE_EQ(a, b) RV_SHADOW_REQUIRE((a) == (b))
#define RV_SHADOW_REQUIRE_LE(a, b) RV_SHADOW_REQUIRE((a) <= (b))
#define RV_SHADOW_REQUIRE_GE(a, b) RV_SHADOW_REQUIRE((a) >= (b))
#define RV_SHADOW_REQUIRE_LT(a, b) RV_SHADOW_REQUIRE((a) < (b))

// A finite sidecar binds real Copy nodes, in source-task order, to events.
// It is intentionally separate from the old model-bound loop/draft interface.
static size_t ShadowIndex(const String& text, size_t limit) {
  std::string s = text;
  RV_SHADOW_REQUIRE(!s.empty() && s.size() <= 3);
  size_t value = 0;
  for (char c : s) { RV_SHADOW_REQUIRE(c >= '0' && c <= '9'); value = value * 10 + c - '0'; }
  RV_SHADOW_REQUIRE_EQ(s, std::to_string(value));
  RV_SHADOW_REQUIRE_LT(value, limit);
  return value;
}

void CodeGenTileLangTPU::EnableRVComparison(const PrimFunc& f, const String& operation,
                                             bool grouped, bool panel) {
  RV_SHADOW_REQUIRE(rv_explain_ && !rv_shadow_ && !rv_reference_ && rv_comparison_entry_.empty());
  RV_SHADOW_REQUIRE(target_programming_model_ == "rv" && target_chip_ == "bm1690e");
  RV_SHADOW_REQUIRE(operation == "add" || operation == "sub" || operation == "mul");
  RV_SHADOW_REQUIRE(f->params.size() == 3 && f->buffer_map.size() == 3);
  auto no_alias = f->GetAttr<Bool>("tir.noalias");
  RV_SHADOW_REQUIRE(no_alias.defined() && no_alias.value()->value);
  for (const auto& kv : f->buffer_map) {
    const auto& b = kv.second;
    RV_SHADOW_REQUIRE(b.scope() == "global" && b->dtype == DataType::Float(16));
    RV_SHADOW_REQUIRE(b->shape.size() == 2 && b->strides.empty() && is_zero(b->elem_offset));
    for (int j = 0; j < 2; ++j) {
      const auto* n = b->shape[j].as<IntImmNode>();
      RV_SHADOW_REQUIRE(n && n->value == (panel ? (j ? 2048 : 64) : (j ? 160 : 4)));
    }
  }
  rv_binary_ = "tl.tpu." + std::string(operation);
  rv_panel_ = panel;
  rv_comparison_entry_ = std::string(panel ? "rv87" : "rv85") + (grouped ? "g" : "s") +
                         std::string(operation);
}

// A panel is replayed 32 times by the device loop. Even direct calls to the
// native description API must establish that it covers all four columns.
static void CheckPanelPointer(const Var& var) {
  const auto* ptr = var->type_annotation.as<PointerTypeNode>();
  RV_SHADOW_REQUIRE(ptr && ptr->storage_scope == "shared.dyn");
  const auto* type = ptr->element_type.as<PrimTypeNode>();
  RV_SHADOW_REQUIRE(type && type->dtype == DataType::Float(16));
}

static void CheckSerialPanel(const PrimFunc& f) {
  const auto* loop = f->body.as<ForNode>();
  RV_SHADOW_REQUIRE(loop && is_zero(loop->min) && is_const_int(loop->extent, 4));
  std::set<const BufferNode*> locals;
  std::set<int64_t> offsets;
  Stmt body = loop->body;
  for (int i = 0; i < 3; ++i) {
    const auto* alloc = body.as<AllocateNode>();
    RV_SHADOW_REQUIRE(alloc && is_one(alloc->condition) && alloc->dtype == DataType::Float(16));
    CheckPanelPointer(alloc->buffer_var);
    const auto* decl = alloc->body.as<DeclBufferNode>();
    RV_SHADOW_REQUIRE(decl && decl->buffer->data.same_as(alloc->buffer_var));
    const auto& b = decl->buffer;
    RV_SHADOW_REQUIRE(locals.insert(b.get()).second && b->strides.empty() && is_zero(b->elem_offset));
    RV_SHADOW_REQUIRE(alloc->extents.size() == 2 && b->shape.size() == 2);
    for (int j = 0; j < 2; ++j) {
      RV_SHADOW_REQUIRE(is_const_int(alloc->extents[j], j ? 512 : 64));
      RV_SHADOW_REQUIRE(is_const_int(b->shape[j], j ? 512 : 64));
    }
    auto addr = f->attrs.GetAttr<PrimExpr>(tl::tpuv7::AddressAttrKey(alloc->buffer_var->name_hint));
    RV_SHADOW_REQUIRE(addr.defined());
    const auto* offset = addr.value().as<IntImmNode>();
    RV_SHADOW_REQUIRE(offset && offset->value % 64 == 0 && offsets.insert(offset->value).second);
    body = decl->body;
  }
  int64_t end = 0;
  for (int64_t addr : offsets) {
    RV_SHADOW_REQUIRE(addr >= end && addr <= 262144 - 1024);
    end = addr + 1024;
  }

  // EnableRVReference has checked the region types, modes and extents.
  const auto* seq = body.as<SeqStmtNode>();
  RV_SHADOW_REQUIRE(seq && seq->seq.size() == 4);
  const BufferNode* slot[3] = {};
  arith::Analyzer analyzer;
  for (size_t k = 0; k < 4; ++k) {
    const auto* stmt = seq->seq[k].as<EvaluateNode>();
    RV_SHADOW_REQUIRE(stmt);
    const auto& args = stmt->value.as<CallNode>()->args;
    RV_SHADOW_REQUIRE(args.size() == (k == 2 ? 4U : 3U));
    for (size_t i = 1; i < args.size(); ++i) {
      const auto* load = args[i].as<CallNode>()->args[0].as<BufferLoadNode>();
      const auto& b = load->buffer;
      RV_SHADOW_REQUIRE(is_zero(load->indices[0]));
      if ((k < 2 && i == 1) || (k == 3 && i == 2)) {
        RV_SHADOW_REQUIRE(b.same_as(f->buffer_map.at(f->params[k == 3 ? 2 : k])));
        RV_SHADOW_REQUIRE(is_zero(analyzer.Simplify(load->indices[1] - loop->loop_var * 512)));
      } else {
        RV_SHADOW_REQUIRE(locals.count(b.get()) && is_zero(load->indices[1]));
        if (k < 2 || (k == 2 && i == 1)) {
          slot[k] = b.get();
        } else {
          RV_SHADOW_REQUIRE(slot[k == 3 ? 2 : i - 2] == b.get());
        }
      }
    }
  }
  RV_SHADOW_REQUIRE(slot[0] != slot[1] && slot[0] != slot[2] && slot[1] != slot[2]);
}

void CodeGenTileLangTPU::EnableRVReference(const PrimFunc& f) {
  RV_SHADOW_REQUIRE(rv_explain_ && !rv_draft_ && !rv_shadow_);
  RV_SHADOW_REQUIRE(target_programming_model_ == "rv" && target_chip_ == "bm1690e");
  RV_SHADOW_REQUIRE(f->params.size() == 3 && f->buffer_map.size() == 3);
  size_t count = 0, adds = 0, loops = 0;
  int64_t extent = 1;
  PostOrderVisit(f->body, [&](const ObjectRef& node) {
    if (const auto* loop = node.as<ForNode>()) {
      auto* n = loop->extent.as<IntImmNode>();
      RV_SHADOW_REQUIRE(is_zero(loop->min) && n && n->value > 0 && n->value <= 8);
      RV_SHADOW_REQUIRE(++loops == 1 && loop->kind == ForKind::kSerial);
      extent = n->value;
    }
    RV_SHADOW_REQUIRE(!node.as<IfThenElseNode>() && !node.as<WhileNode>());
    if (const auto* eval = node.as<EvaluateNode>()) {
      const auto* call = eval->value.as<CallNode>();
      RV_SHADOW_REQUIRE(call && call->op.same_as(builtin::call_extern()) && !call->args.empty());
      const auto* op = call->args[0].as<StringImmNode>();
      RV_SHADOW_REQUIRE(op && (op->value == "tl.tpu.copy" || op->value == rv_binary_));
      const bool add = op->value == rv_binary_;
      RV_SHADOW_REQUIRE_EQ(call->args.size(), add ? 4U : 3U);
      int globals = 0;
      for (size_t i = 1; i < call->args.size(); ++i) {
        const auto* r = call->args[i].as<CallNode>();
        RV_SHADOW_REQUIRE(r && r->op.same_as(tl::RegionOp::Get()) && r->args.size() == 4);
        const auto* b = r->args[0].as<BufferLoadNode>();
        const auto* m = r->args[1].as<IntImmNode>();
        RV_SHADOW_REQUIRE(m && m->value == (add ? (i == 1 ? 2 : 1) : int(i)));
        RV_SHADOW_REQUIRE(b && b->buffer->dtype == DataType::Float(16) && b->indices.size() == 2);
        globals += b->buffer.scope() == "global";
        for (int j = 0; j < 2; ++j) {
          const auto* d = r->args[j + 2].as<IntImmNode>();
          RV_SHADOW_REQUIRE(d && d->value == (rv_panel_ ? (j ? 512 : 64) : (j ? 32 : 4)));
        }
      }
      RV_SHADOW_REQUIRE_EQ(globals, add ? 0 : 1);
      ++count;
      adds += add;
    }
  });
  RV_SHADOW_REQUIRE(adds && adds < count && extent * count <= 32);
  if (!rv_comparison_entry_.empty()) {
    RV_SHADOW_REQUIRE(count == adds * 4 && adds * extent == (rv_panel_ ? 4 : 5));
  }
  if (rv_panel_) CheckSerialPanel(f);
  rv_reference_ = true;
}

void CodeGenTileLangTPU::EnableRVShadow(
    const Array<Map<String, String>>& events, const Array<PrimExpr>& source_calls,
    bool model_wait, bool mixed, bool synthetic_tr, bool serial_layout) {
  RV_SHADOW_REQUIRE(!serial_layout || synthetic_tr);
  RV_SHADOW_REQUIRE(!mixed || !model_wait);
  RV_SHADOW_REQUIRE(!synthetic_tr || mixed);
  rv_shadow_synthetic_tr_ = synthetic_tr;
  std::string pool, stem;
  size_t group_size = 0;
  bool needs_add = false, changed = false;
  rv_shadow_mixed_ = mixed;
  RV_SHADOW_REQUIRE_EQ(target_programming_model_, "rv");
  if (model_wait || mixed) RV_SHADOW_REQUIRE_EQ(target_chip_, "bm1690e");
  RV_SHADOW_REQUIRE(!rv_draft_ && !rv_shadow_);
  RV_SHADOW_REQUIRE_GE(source_calls.size(), 1U); RV_SHADOW_REQUIRE_LE(source_calls.size(), 32U);
  RV_SHADOW_REQUIRE_GE(events.size(), 3U); RV_SHADOW_REQUIRE_LE(events.size(), 128U);
  std::set<size_t> issued;
  std::set<std::string> tasks;
  size_t nodes = 0;
  for (size_t i = 0; i < events.size();) {
    const auto& e = events[i];
    RV_SHADOW_REQUIRE(e.count("kind"));
    std::string kind = e.at("kind");
    if (kind == "configure") {
      RV_SHADOW_REQUIRE_EQ(e.size(), synthetic_tr ? 9U : 6U);
      RV_SHADOW_REQUIRE_LT(i + 1, events.size());
      const auto& next = events[i + 1]; RV_SHADOW_REQUIRE_EQ(next.size(), synthetic_tr ? 9U : 6U);
      RV_SHADOW_REQUIRE(next.count("kind"));
      RV_SHADOW_REQUIRE_EQ(std::string(next.at("kind")), "issue");
      for (const char* k : {"task", "origin", "iteration", "source_ordinal", "node_index"}) {
        RV_SHADOW_REQUIRE(e.count(k) && next.count(k));
        RV_SHADOW_REQUIRE_EQ(std::string(e.at(k)), std::string(next.at(k)));
      }
      size_t n = ShadowIndex(e.at("source_ordinal"), source_calls.size());
      RV_SHADOW_REQUIRE(!serial_layout || n == nodes);
      RV_SHADOW_REQUIRE(issued.insert(n).second);
      RV_SHADOW_REQUIRE(tasks.insert(std::string(e.at("task"))).second);
      RV_SHADOW_REQUIRE(!std::string(e.at("task")).empty() && !std::string(e.at("origin")).empty());
      RV_SHADOW_REQUIRE_EQ(ShadowIndex(e.at("node_index"), 32), nodes++);
      RV_SHADOW_REQUIRE(source_calls[n].as<CallNode>());
      RV_SHADOW_REQUIRE(source_calls[n]->span.defined());
      std::string tag = source_calls[n]->span->source_name->name;
      const std::string prefix = "rv-shadow-source:";
      std::string suffix = ":" + std::to_string(n);
      if (synthetic_tr) {
        // The source span was installed before reordering. Equality of the
        // two caller event records alone cannot establish instance identity.
        for (const char* k : {"task", "origin", "iteration", "pool"}) {
          RV_SHADOW_REQUIRE(e.count(k));
          const std::string component = e.at(k);
          RV_SHADOW_REQUIRE(!component.empty() && component.find('|') == std::string::npos);
          suffix += "|" + component;
        }
      }
      RV_SHADOW_REQUIRE_EQ(tag.size(), prefix.size() + 64 + suffix.size());
      RV_SHADOW_REQUIRE_EQ(tag.substr(0, prefix.size()), prefix);
      RV_SHADOW_REQUIRE_EQ(tag.substr(prefix.size() + 64), suffix);
      for (char ch : tag.substr(prefix.size(), 64)) RV_SHADOW_REQUIRE(std::isxdigit(ch));
      for (size_t j = 0; j < n; ++j) RV_SHADOW_REQUIRE(!source_calls[n].same_as(source_calls[j]));
      if (synthetic_tr) {
        for (const char* k : {"pool", "load_tr", "span"}) {
          RV_SHADOW_REQUIRE(e.count(k) && next.count(k));
          RV_SHADOW_REQUIRE_EQ(std::string(e.at(k)), std::string(next.at(k)));
        }
        RV_SHADOW_REQUIRE_EQ(tag, std::string(e.at("span")));
        if (stem.empty()) stem = tag.substr(0, prefix.size() + 64);
        RV_SHADOW_REQUIRE_EQ(stem, tag.substr(0, prefix.size() + 64));
        const std::string key = "synthetic-load-tr-v1:";
        if (pool.empty()) pool = e.at("pool");
        RV_SHADOW_REQUIRE_EQ(pool, std::string(e.at("pool")));
        RV_SHADOW_REQUIRE_EQ(pool.substr(0, key.size()), key);
        size_t spare = ShadowIndex(pool.substr(key.size()), 32);
        RV_SHADOW_REQUIRE_GE(spare, 11U);
        size_t tr = ShadowIndex(e.at("load_tr"), 32);
        RV_SHADOW_REQUIRE_LE(++group_size, 2U);
        const auto* call = source_calls[n].as<CallNode>();
        RV_SHADOW_REQUIRE(call->args.size() >= 3U);
        const auto* name = call->args[0].as<StringImmNode>();
        RV_SHADOW_REQUIRE(name);
        bool add = name->value == rv_binary_;
        RV_SHADOW_REQUIRE(add || name->value == "tl.tpu.copy");
        const auto* region = call->args[1].as<CallNode>();
        RV_SHADOW_REQUIRE(region && !region->args.empty());
        const auto* src = region->args[0].as<BufferLoadNode>();
        RV_SHADOW_REQUIRE(src);
        bool load = !add && src->buffer.scope() == "global";
        RV_SHADOW_REQUIRE(group_size == 1 || (needs_add && add));
        RV_SHADOW_REQUIRE(i + 2 < events.size() && events[i+2].count("kind"));
        bool paired = std::string(events[i+2].at("kind")) == "configure";
        RV_SHADOW_REQUIRE(!paired || (load && group_size == 1));
        RV_SHADOW_REQUIRE_EQ(tr, paired ? spare : load ? 9U : 0U);
        needs_add = paired;
        changed |= paired;
      }
      i += 2;
    } else {
      RV_SHADOW_REQUIRE(!needs_add);
      group_size = 0;
      RV_SHADOW_REQUIRE_EQ(kind, "wait"); RV_SHADOW_REQUIRE_EQ(e.size(), 5U);
      for (const char* k : {"event_id", "node_index", "coverage", "covers"}) RV_SHADOW_REQUIRE(e.count(k));
      RV_SHADOW_REQUIRE(i > 0 && std::string(events[i-1].at("kind")) == "issue");
      RV_SHADOW_REQUIRE_EQ(ShadowIndex(e.at("event_id"), 128), i);
      RV_SHADOW_REQUIRE_EQ(ShadowIndex(e.at("node_index"), 33), nodes);
      RV_SHADOW_REQUIRE_EQ(std::string(e.at("coverage")), "all_prior_tasks");
      std::string covers = e.at("covers"), expected;
      for (size_t n : issued) { if (!expected.empty()) expected += ","; expected += std::to_string(n); }
      RV_SHADOW_REQUIRE_EQ(covers, expected);  // canonical set: no future, omission or duplicate
      ++i;
    }
  }
  // The dedicated source-order outlet takes singleton groups only.
  RV_SHADOW_REQUIRE(!synthetic_tr || ((serial_layout || rv_static_serial_) ? !changed : changed));
  RV_SHADOW_REQUIRE_EQ(issued.size(), source_calls.size());
  RV_SHADOW_REQUIRE_EQ(std::string(events.back().at("kind")), "wait");
  rv_shadow_ = true; rv_shadow_events_ = events; rv_shadow_calls_ = source_calls;
  rv_shadow_model_wait_ = model_wait;
  EnableRVExplain();
}

void CodeGenTileLangTPU::EnableRVScopes(
    const Map<String, String>& header, const Array<Map<String, String>>& actions) {
  RV_SHADOW_REQUIRE(rv_shadow_ && rv_shadow_synthetic_tr_ && rv_shadow_mixed_ &&
                    !rv_shadow_model_wait_ && rv_scope_entity_.empty());
  for (auto key : {"version", "entity", "pool", "route", "count", "limit"})
    RV_SHADOW_REQUIRE(header.count(key));
  RV_SHADOW_REQUIRE_EQ(header.size(), 6U);
  RV_SHADOW_REQUIRE_EQ(std::string(header.at("version")), "synthetic-scopes-v3");
  RV_SHADOW_REQUIRE_EQ(std::string(header.at("pool")), std::string(rv_shadow_events_[0].at("pool")));
  RV_SHADOW_REQUIRE_EQ(ShadowIndex(header.at("count"), 33), actions.size());
  RV_SHADOW_REQUIRE_LE(actions.size(), ShadowIndex(header.at("limit"), 33));
  RV_SHADOW_REQUIRE_EQ(actions.size() % 2, 0U);
  rv_scope_entity_ = header.at("entity");
  RV_SHADOW_REQUIRE_EQ(rv_scope_entity_.size(), 64U);
  for (unsigned char c : rv_scope_entity_) RV_SHADOW_REQUIRE(std::isxdigit(c));
  rv_scope_route_ = header.at("route");

  // EnableRVShadow has validated each complete load/Add pair and the pool.
  // A controlled pair needs an earlier drain and a separate following wait.
  const auto& events = rv_shadow_events_;
  std::vector<size_t> waits;
  for (size_t i = 0; i < events.size(); ++i)
    if (events[i].at("kind") == "wait") waits.push_back(i);
  size_t previous = 0;
  for (size_t j = 0; j < actions.size(); ++j) {
    const auto& a = actions[j];
    for (auto key : {"id", "kind", "group", "left", "right", "entity"})
      RV_SHADOW_REQUIRE(a.count(key));
    RV_SHADOW_REQUIRE_EQ(a.size(), 6U);
    RV_SHADOW_REQUIRE_EQ(std::string(a.at("entity")), rv_scope_entity_);
    RV_SHADOW_REQUIRE_EQ(ShadowIndex(a.at("id"), 32), j);
    size_t g = ShadowIndex(a.at("group"), waits.size());
    RV_SHADOW_REQUIRE(g > 0 && waits[g] == waits[g-1]+5);
    bool open = j % 2 == 0;
    RV_SHADOW_REQUIRE(open ? g > previous : g == previous);
    RV_SHADOW_REQUIRE_EQ(std::string(a.at("kind")), open ? "open" : "close");
    size_t right = open ? waits[g-1]+1 : waits[g];
    RV_SHADOW_REQUIRE_EQ(ShadowIndex(a.at("left"), events.size()), right-1);
    RV_SHADOW_REQUIRE_EQ(ShadowIndex(a.at("right"), events.size()), right);
    rv_scope_boundaries_.push_back({right, g, open});
    previous = g;
  }
}

void CodeGenTileLangTPU::EmitRVScopeBoundary() {
  if (rv_scope_cursor_ == rv_scope_boundaries_.size()) return;
  const auto& boundary = rv_scope_boundaries_[rv_scope_cursor_];
  if (boundary.right != rv_shadow_cursor_) return;
  std::string kind = boundary.open ? "open" : "close";
  PrintIndent();
  stream << "__tilelang_shadow_scope_" << kind << "(" << rv_scope_cursor_ << ");\n";
  RecordRVEvent({{"kind", "shadow_scope"}, {"action", kind},
                 {"id", std::to_string(rv_scope_cursor_)}, {"entity", rv_scope_entity_},
                 {"group", std::to_string(boundary.group)},
                 {"right", std::to_string(rv_shadow_cursor_)}});
  ++rv_scope_cursor_;
}

// Validate the V2 source schedule first. The second table may split any
// original pair, but can retain only its first independent load/Add pair.
void CodeGenTileLangTPU::EnableRVStaticSerial(
    const PrimFunc& f, const Array<Map<String, String>>& events,
    const Array<PrimExpr>& calls, const Map<String, String>& header,
    const Array<Map<String, String>>& instructions, bool first_pair_test, bool direction) {
  RV_SHADOW_REQUIRE(!rv_reference_ && !rv_order_ && !rv_static_serial_);
  RV_SHADOW_REQUIRE_EQ(f->params.size(), 3U);
  RV_SHADOW_REQUIRE_EQ(f->buffer_map.size(), 3U);
  auto disjoint = f->GetAttr<Bool>("tir.noalias");
  RV_SHADOW_REQUIRE(disjoint.defined() && disjoint.value()->value);
  std::set<const VarNode*> buffers;
  for (const auto& arg : f->params) {
    RV_SHADOW_REQUIRE(f->buffer_map.count(arg));
    Buffer b = f->buffer_map.at(arg);
    RV_SHADOW_REQUIRE(buffers.insert(b->data.get()).second && b.scope() == "global");
    RV_SHADOW_REQUIRE(b->dtype == DataType::Float(16) && b->shape.size() == 2U);
    RV_SHADOW_REQUIRE(b->strides.empty() && is_zero(b->elem_offset));
    for (int j = 0; j < 2; ++j) {
      auto* dim = b->shape[j].as<IntImmNode>();
      RV_SHADOW_REQUIRE(dim && dim->value == (j ? 64 : 4));
    }
  }
  RV_SHADOW_REQUIRE(header.count("variant"));
  const bool layout = header.at("variant") == "S_layout";
  RV_SHADOW_REQUIRE(calls.size() == 8);
  if (first_pair_test) {
    const auto& variant = header.at("variant");
    if (direction) {
      // These switches affect the issue stream only. The visitor and
      // descriptor preparation always follow the allocated module.
      rv_direction_ = true;
      rv_reverse_ = variant == "G_pre_rev" || variant == "G_pre_rev_par";
      rv_parallel_ = variant == "G_pre_par" || variant == "G_pre_rev_par";
      RV_SHADOW_REQUIRE(rv_reverse_ || rv_parallel_);
    } else {
      RV_SHADOW_REQUIRE(variant == "S_desc" || variant == "G_late" || variant == "G_pre");
    }
    // A single original load/Add pair. Validate its complete V2 event table
    // before switching to concrete test waits. No model-wait provider.
    RV_SHADOW_REQUIRE(events.size() + 1 == 3 * calls.size());
    EnableRVShadow(events, calls, false, true, true, false);
    rv_static_serial_ = true;
  } else {
    RV_SHADOW_REQUIRE(layout || header.at("variant") == "S_order");
    RV_SHADOW_REQUIRE(events.size() == 3 * calls.size());
    rv_static_serial_ = true;
    EnableRVShadow(events, calls, false, true, true, layout);
  }
  EnableRVOrder(header, instructions);
  bool permuted = false;
  for (auto row : instructions) permuted |= row.at("rank") != row.at("source");
  RV_SHADOW_REQUIRE(permuted != layout);
  if (first_pair_test) {
    RV_SHADOW_REQUIRE(rv_rename_rank_ >= 0);
    RV_SHADOW_REQUIRE((rv_pair_rank_ >= 0) == (direction || header.at("variant") == "G_pre"));
  } else {
    RV_SHADOW_REQUIRE(rv_pair_rank_ < 0 && rv_rename_rank_ < 0);
  }
}

void CodeGenTileLangTPU::EnableRVOrder(const Map<String, String>& header,
                                        const Array<Map<String, String>>& instructions,
                                        bool subset) {
  RV_SHADOW_REQUIRE(rv_shadow_synthetic_tr_ && rv_shadow_mixed_ && !rv_shadow_model_wait_);
  RV_SHADOW_REQUIRE(!rv_order_ && rv_scope_entity_.empty());
  RV_SHADOW_REQUIRE_EQ(header.size(), subset ? 8U : 4U);
  for (const char* k : {"version", "pool", "variant", "route"}) RV_SHADOW_REQUIRE(header.count(k));
  rv_subset_ = subset;
  std::string mask;
  size_t pairs = 0, uses = 0, budget = 0;
  bool joining = false;
  if (subset) {
    RV_SHADOW_REQUIRE(!rv_static_serial_ && header.at("variant") == "late_subset");
    for (const char* k : {"mask", "uses", "lifetime", "credits"})
      RV_SHADOW_REQUIRE(header.count(k));
    mask = header.at("mask");
    RV_SHADOW_REQUIRE(!mask.empty() && mask.size() <= 4 &&
                      mask.find_first_not_of("01") == std::string::npos);
    budget = ShadowIndex(header.at("uses"), 5);
  }
  const bool serial_tr = header.at("variant") == "S_desc";
  const bool layout = header.at("variant") == "S_layout";
  RV_SHADOW_REQUIRE(header.at("version") ==
                    (rv_direction_ ? "rv-pair-direction-v1" :
                     subset ? "rv-pair-subset-v1" : layout ? "rv-serial-layout-v1" : serial_tr ? "rv-order-v2" : "rv-order-v1"));
  RV_SHADOW_REQUIRE(header.at("pool") == rv_shadow_events_[0].at("pool"));
  const bool late = subset || (rv_static_serial_ && header.at("variant") == "G_late");
  const bool grouped = rv_direction_ || header.at("variant") == "G_pre" || late;
  RV_SHADOW_REQUIRE(layout || serial_tr || grouped || header.at("variant") == "S_order");
  RV_SHADOW_REQUIRE_EQ(instructions.size(), rv_shadow_calls_.size());
  size_t cursor = 0, event = 0;
  std::string prefix;
  for (size_t i = 0; i < instructions.size(); ++i) {
    const auto& row = instructions[i];
    const auto& e = rv_shadow_events_[cursor];
    RV_SHADOW_REQUIRE_EQ(row.size(), (subset || rv_direction_) ? 8U : 7U);
    for (const char* k : {"rank", "source", "span", "step", "tr", "wait", "prefix"})
      RV_SHADOW_REQUIRE(row.count(k));
    RV_SHADOW_REQUIRE_EQ(ShadowIndex(row.at("rank"), 32), i);
    RV_SHADOW_REQUIRE(row.at("span") == e.at("span") && row.at("source") == e.at("source_ordinal"));
    cursor += 2;
    bool old_end = rv_shadow_events_[cursor].at("kind") == "wait";
    RV_SHADOW_REQUIRE(!layout || (old_end && ShadowIndex(row.at("source"), 32) == i));
    if (old_end) ++cursor;
    // EnableRVShadow has checked the original paired load, source span and pool.
    bool keep = (grouped || serial_tr) && !old_end && rv_rename_rank_ < 0;
    if (subset) {
      RV_SHADOW_REQUIRE(old_end || (!joining && pairs < mask.size()));
      keep = !old_end && mask[pairs++] == '1';
      if (keep) {
        ++uses;
        RV_SHADOW_REQUIRE(uses <= budget);
      }
      // The spare configuration is held through this group's wait.
      RV_SHADOW_REQUIRE(row.count("generation"));
      RV_SHADOW_REQUIRE_EQ(ShadowIndex(row.at("generation"), 5), keep || joining ? uses : 0U);
    } else if (keep) {
      rv_rename_rank_ = static_cast<int>(i);
    }
    const bool first = grouped && keep;
    // Only preconfiguration defers the load. Late configuration keeps
    // the load's issue in place and shares the following Add's wait.
    if (first && !late) rv_pair_rank_ = static_cast<int>(i);
    const bool last = subset ? joining :
        grouped && rv_rename_rank_ >= 0 && static_cast<int>(i) == rv_rename_rank_ + 1;
    joining = subset && keep;
    const char* step = first ? (late ? "late" : "prepare") : last ? "join" : keep ? "rename" : "single";
    RV_SHADOW_REQUIRE(row.at("step") == step);
    size_t tr = ShadowIndex(e.at("load_tr"), 32);
    RV_SHADOW_REQUIRE_EQ(ShadowIndex(row.at("tr"), 32), keep ? tr : tr ? 9U : 0U);
    if (rv_direction_) {
      const size_t issue = !rv_reverse_ ? i : first ? i + 1 : last ? i - 1 : i;
      RV_SHADOW_REQUIRE(row.count("issue_rank"));
      RV_SHADOW_REQUIRE_EQ(ShadowIndex(row.at("issue_rank"), 8), issue);
    }
    if (!(first && rv_reverse_)) {
      if (i) prefix += ",";
      prefix += std::string(e.at("source_ordinal"));
      if (last && rv_reverse_) {
        RV_SHADOW_REQUIRE(i > 0);
        prefix += "," + std::string(instructions[i - 1].at("source"));
      }
    }
    event += 2;
    if (last && rv_parallel_) event += 2;
    RV_SHADOW_REQUIRE(row.at("prefix") == (first ? "" : prefix));
    RV_SHADOW_REQUIRE(row.at("wait") == (first ? "-" : std::to_string(event)));
    rv_order_waits_.push_back(first ? -1 : static_cast<int>(event++));
  }
  RV_SHADOW_REQUIRE(cursor == rv_shadow_events_.size());
  if (subset) {
    RV_SHADOW_REQUIRE(!joining && pairs == mask.size() && budget == uses);
    // This record describes the actual leases, not the policy's upper bound.
    const char* lifetime = !uses ? "none" : uses == 1 ? "once" : "per_group";
    RV_SHADOW_REQUIRE(header.at("lifetime") == lifetime);
    RV_SHADOW_REQUIRE_EQ(ShadowIndex(header.at("credits"), 3), uses ? 2U : 1U);
  } else {
    RV_SHADOW_REQUIRE(!grouped || rv_rename_rank_ >= 0);
  }
  RV_SHADOW_REQUIRE(!serial_tr || (rv_rename_rank_ >= 0 && rv_pair_rank_ < 0));
  rv_scope_route_ = header.at("route");
  rv_order_ = true;
}

void CodeGenTileLangTPU::OrderSegment(int rank, const char* part) {
  const size_t end = stream.str().size();
  RecordRVEvent({{"kind", "order_segment"}, {"rank", std::to_string(rank)},
                 {"part", part}, {"begin", std::to_string(rv_order_offset_)},
                 {"end", std::to_string(end)}});
  rv_order_offset_ = end;
}

void CodeGenTileLangTPU::FinishOrderedTask() {
  const int rank = rv_task_index_ - 1;
  if (rv_shadow_events_[rv_shadow_cursor_].at("kind") == "wait") ++rv_shadow_cursor_;
  int id = rv_order_waits_[rank];
  if (id < 0) return;
  PrintIndent();
  if (rv_static_serial_ || !rv_comparison_entry_.empty()) {
    stream << "rvt_sync_i(0xdeadbeef, 0);\n";
  } else {
    stream << "__tilelang_shadow_wait(" << id << ", 0xdeadbeef, 0);\n";
  }
  OrderSegment(rank, "wait");
}

void CodeGenTileLangTPU::EmitRVShadowWaits() {
  while (rv_shadow_cursor_ < rv_shadow_events_.size() &&
         std::string(rv_shadow_events_[rv_shadow_cursor_].at("kind")) == "wait") {
    const auto& e = rv_shadow_events_[rv_shadow_cursor_];
    EmitRVScopeBoundary();  // Last issue has returned.
    PrintIndent();
    if (rv_shadow_model_wait_) {
      // Reviewed model branch only: tag is ignored and engine 0 visits both
      // snapshots, then the auxiliary poll. This text grants no execution right.
      stream << "rvt_sync_i(0, 0);\n";
      RecordRVEvent({{"kind", "shadow_model_wait"}, {"event_id", e.at("event_id")},
                     {"coverage", e.at("coverage")}, {"binding", "CONDITIONAL_MODEL_ONLY"},
                     {"rule", "rv-model-prefix-wait-v1"}, {"tag", "0"}, {"engine", "0"}});
    } else {
      stream << "__tilelang_shadow_wait(" << e.at("event_id") << ");\n";
      RecordRVEvent({{"kind", "shadow_wait"}, {"event_id", e.at("event_id")},
                     {"coverage", e.at("coverage")}, {"binding", "UNBOUND"}});
    }
    ++rv_shadow_cursor_;
    EmitRVScopeBoundary();  // After the original marker, before the next operation.
  }
}

void CodeGenTileLangTPU::EmitRVDraftWait(size_t index) {
  const auto& e = rv_draft_events_[index];
  PrintIndent();
  stream << "rvt_sync_i(" << e.at("tag") << ", " << e.at("engine") << ");\n";
  RecordRVEvent({{"kind", "candidate_wait"}, {"plan_index", std::to_string(index)},
                 {"rule", e.at("rule")}, {"tag", e.at("tag")}, {"engine", e.at("engine")},
                 {"binding", std::string(e.at("rule")) != "rvt-global-unbound-v1" ? "MODEL_ONLY" : "UNBOUND"}});
}

void CodeGenTileLangTPU::PrintFuncPrefix(std::ostream &) {}

class TPUExternUsageExtractor : public tir::StmtExprVisitor {
private:
  void VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(builtin::call_extern()) && !op->args.empty()) {
      if (const auto *name = op->args[0].as<StringImmNode>()) {
        const std::string &value = name->value;
        has_portable_tpu_op |= value.rfind("tl.tpu.", 0) == 0;
        has_raw_rvt_op |= value.rfind("rvt_", 0) == 0;
      }
    }
    StmtExprVisitor::VisitExpr_(op);
  }

public:
  bool has_portable_tpu_op{false};
  bool has_raw_rvt_op{false};
};

bool IsValidRawRVTSymbol(const std::string &name) {
  if (name.rfind("rvt_", 0) != 0 || name.size() == 4U) {
    return false;
  }
  return std::all_of(name.begin() + 4, name.end(), [](unsigned char character) {
    return std::isalnum(character) != 0 || character == '_';
  });
}

void CodeGenTileLangTPU::PrintExtraAttrs(const PrimFunc &f, std::ostream &os) {}

std::string CodeGenTileLangTPU::Finish() {
  decl_stream << "/* TileLang TPU target: " << target_chip_
              << ", programming model: " << target_programming_model_
              << " */\n";
  decl_stream << "#include \"ppl_helper.h\"\n";
  if (uses_rvt_api_) {
    // RVT calls use the vendor ABI directly. Do not permit an accidental
    // implicit declaration in a TPU-Kernel build: only the RV programming
    // model sets TILELANG_TPU_RV and selects a PPL package with rvt_api.h.
    decl_stream << "#ifndef TILELANG_TPU_RV\n"
                << "#error \"RVT externs require "
                   "-tpu-programming-model=rv\"\n"
                << "#endif\n"
                << "#include \"atomic_def.h\"\n"
                << "#include \"rvt_api.h\"\n";
    if (uses_opaque_raw_rvt_) {
      decl_stream << "#define TILELANG_TPU_OPAQUE_RAW_RVT_ABI 1\n";
    }
  }
  if (uses_tpukernel_api_) {
    decl_stream << "#ifndef TILELANG_TPU_TPUKERNEL\n"
                << "#error \"TPU-Kernel externs require "
                   "-tpu-programming-model=tpukernel\"\n"
                << "#endif\n";
  }
  decl_stream << "typedef struct {\n"
              << "    dim4 shape;\n"
              << "    dim4 stride;\n"
              << "    global_addr_t addr;\n"
              << "    bool default_stride;\n"
              << "} __tilelang_tpu_tensor_info;\n\n";
  return CodeGenC::Finish();
}

void CodeGenTileLangTPU::VisitStmt_(const tir::ForNode *op) {
  ICHECK(op->kind == tir::ForKind::kSerial ||
         op->kind == tir::ForKind::kUnrolled)
      << "TPU source codegen supports only serial and unrolled loops; loop "
         "kind "
      << op->kind
      << " must be consumed by a target pass instead of being silently "
         "serialized";

  if (op->kind == tir::ForKind::kUnrolled) {
    PrintIndent();
    stream << "#pragma unroll\n";
  }
  std::string extent =
      PrintExpr(arith::Analyzer().Simplify(op->extent + op->min));
  PrintIndent();
  std::string vid = AllocVarID(op->loop_var.get());
  std::string start = PrintExpr(op->min);
  stream << "for (";
  PrintType(op->loop_var.dtype(), stream);
  stream << ' ' << vid << " = " << start << "; " << vid << " < " << extent
         << "; ++" << vid << ") {\n";
  int for_scope = BeginScope();
  loop_var_ranges_.push_back(
      {op->loop_var, Range::FromMinExtent(op->min, op->extent)});
  PrintStmt(op->body);
  loop_var_ranges_.pop_back();
  this->EndScope(for_scope);
  PrintIndent();
  stream << "}\n";
}

void CodeGenTileLangTPU::BindThreadIndex(const IterVar &iv) {
  LOG(FATAL) << "GPU thread binding " << iv->thread_tag
             << " reached TPU codegen; lower it to an explicit TPU semantic "
                "operation before source emission";
}

void CodeGenTileLangTPU::PrintType(DataType t, std::ostream &os) { // NOLINT(*)
  ICHECK(t.is_scalar())
      << "Vector dtype " << t
      << " reached TPU codegen; the TPU residual-IR contract is scalar-only";
  if (t.is_handle()) {
    os << "void*";
    return;
  }

  if (t.is_void()) {
    os << "void";
    return;
  }

  if (t.is_float()) {
    switch (t.bits()) {
    case 16:
      os << "half_t";
      return;
    case 32:
      os << "float";
      return;
    case 64:
      os << "double";
      return;
    default:
      LOG(FATAL) << "Unsupported TPU floating-point type " << t;
    }
  } else if (t.is_bfloat16()) {
    os << "bfloat16_t";
    return;
  } else if (t.is_float8()) {
    os << "uint8_t";
    return;
  } else if (t == DataType::Bool()) {
    os << "bool";
    return;
  } else if (t.is_uint() || t.is_int()) {
    const bool is_unsigned = t.is_uint();
    switch (t.bits()) {
    case 1:
    case 4:
      os << (is_unsigned ? "unsigned int" : "int");
      return;
    case 8:
      os << (is_unsigned ? "uint8_t" : "int8_t");
      return;
    case 16:
      os << (is_unsigned ? "uint16_t" : "int16_t");
      return;
    case 32:
      os << (is_unsigned ? "uint32_t" : "int32_t");
      return;
    case 64:
      os << (is_unsigned ? "uint64_t" : "int64_t");
      return;
    default:
      LOG(FATAL) << "Unsupported TPU integer type " << t;
    }
  }
  LOG(FATAL) << "Cannot convert type " << t << " to a TPU C ABI type";
}

void CodeGenTileLangTPU::PrintVecBinaryOp(const std::string &op, DataType t,
                                          PrimExpr lhs, PrimExpr rhs,
                                          std::ostream &os) { // NOLINT(*)
  LOG(FATAL) << "Vector binary operation " << op << " with dtype " << t
             << " reached scalar-only TPU codegen";
}

void CodeGenTileLangTPU::PrintVecElemLoad(const std::string &vec, DataType t,
                                          int i,
                                          std::ostream &os) { // NOLINT(*)
  LOG(FATAL) << "Vector element load " << vec << "[" << i << "] of dtype " << t
             << " reached scalar-only TPU codegen";
}

void CodeGenTileLangTPU::PrintVecElemStore(const std::string &vec, DataType t,
                                           int i, const std::string &value) {
  LOG(FATAL) << "Vector element store " << vec << "[" << i << "] of dtype " << t
             << " reached scalar-only TPU codegen";
}

void CodeGenTileLangTPU::PrintStorageSync(const CallNode *op) {
  LOG(FATAL) << "GPU storage synchronization reached TPU codegen; it has no "
                "implicit TPU-Kernel or RV Tensor meaning";
}

void CodeGenTileLangTPU::PrintStorageScope(const std::string &scope,
                                           std::ostream &os) { // NOLINT(*)
  LOG(FATAL) << "Unlowered pointer storage scope " << scope
             << " reached TPU codegen; TPU local storage must use the "
                "compiler-owned tensor descriptor path";
}

std::string CodeGenTileLangTPU::CastFromTo(std::string value, DataType from,
                                           DataType target) {
  if (from == target)
    return value;
  std::ostringstream os;
  os << "((";
  this->PrintType(target, os);
  os << ")";
  if (from.is_float16() && (target.is_int() || target.is_uint()) &&
      target.bits() == 8) {
    os << "(";
    if (target.is_uint()) {
      os << "u";
    }
    os << "int)";
  }
  os << value << ")";
  return os.str();
}

void CodeGenTileLangTPU::VisitExpr_(const CastNode *op, std::ostream &os) {
  DataType from_ty = op->value.dtype();
  DataType target_ty = op->dtype;
  ICHECK_EQ(target_ty.lanes(), from_ty.lanes());
  ICHECK(from_ty.is_scalar())
      << "Vector cast from " << from_ty << " to " << target_ty
      << " reached scalar-only TPU codegen";
  CodeGenC::VisitExpr_(op, os);
}

void CodeGenTileLangTPU::PrintCallExtern(Type ret_type, String global_symbol,
                                         const Array<PrimExpr> &args,
                                         bool skip_first_arg,
                                         std::ostream &os) { // NOLINT(*)
  DataType ret_dtype = GetRuntimeDataType(ret_type);
  ICHECK(!ret_dtype.is_vector()) << "Vector external return type " << ret_dtype
                                 << " reached scalar-only TPU codegen";
  CodeGenC::PrintCallExtern(ret_type, global_symbol, args, skip_first_arg, os);
}

// Print a reference expression to a buffer.
std::string CodeGenTileLangTPU::GetBufferRef(DataType t,
                                             const BufferNode *buffer,
                                             PrimExpr index) {
  const VarNode *buffer_var = buffer->data.get();
  ICHECK(!global_buffer_descriptor_.count(buffer_var) &&
         !buffer_addrs_.count(buffer_var))
      << "Direct scalar BufferLoad/BufferStore on TPU tensor descriptor "
      << buffer->name
      << " is unsupported; move data with tl.tpu.copy and compute through a "
         "typed tl.tpu.* or tl.tpukernel.* semantic operation";
  std::ostringstream os;
  std::string vid = GetVarID(buffer_var);
  std::string scope;
  if (alloc_storage_scope_.count(buffer_var)) {
    scope = alloc_storage_scope_.at(buffer_var);
  }
  auto ptr_cast = [this, scope](DataType pointed_to) {
    std::ostringstream ptr_os;
    ptr_os << "(";
    if (!scope.empty() && IsScopePartOfType()) {
      PrintStorageScope(scope, ptr_os);
    }
    PrintType(pointed_to, ptr_os);
    ptr_os << "*)";
    return ptr_os.str();
  };

  DataType buffer_element_dtype = buffer->dtype;

  std::string buffer_str = vid;
  if (!HandleTypeMatch(buffer_var, buffer_element_dtype)) {
    std::stringstream temp;
    temp << "(" << ptr_cast(buffer_element_dtype) << vid << ")";
    buffer_str = temp.str();
  }

  std::string index_str = PrintExpr(index);
  if (t.bits() == 4 || (t.bits() == 1 && t.is_int())) {
    // PrintType uses an int backing scalar for bool and 4-bit integers. In
    // most cases,
    // we divide by the number of lanes to determine the index.
    // However, the backing type for scalar int4 and scalar bool is
    // int32.  Therefore, we need to divide by the ratio of their
    // sizes in that case.
    int div_factor = (t.lanes() == 1) ? (32 / t.bits()) : t.lanes();

    os << "*("
       << "(" << ptr_cast(t) << vid << ")"
       << " + " << index_str << " / " << div_factor << ")";
  } else if (t == buffer_element_dtype) {
    os << buffer_str << "[" << index_str << "]";
  } else {
    os << "*" << ptr_cast(t) << "(" << buffer_str << " + " << index_str << ")";
  }

  return os.str();
}

CodeGenTileLangTPU::SemanticTensorOperand
CodeGenTileLangTPU::ParseWholeBufferRegion(const PrimExpr &expr,
                                           const std::string &context,
                                           int expected_access_mask,
                                           bool allow_matrix) const {
  const auto *region = expr.as<CallNode>();
  ICHECK(region && region->op.same_as(tl::RegionOp::Get()))
      << context << " must be a canonical whole-buffer tl.region operand";
  ICHECK(region->dtype.is_handle())
      << context << " tl.region must have handle dtype";
  ICHECK_GE(region->args.size(), 3U)
      << context
      << " unsupported tensor rank 0; TPU descriptors require rank 1 through 4";
  ICHECK_LE(region->args.size(), 6U)
      << context << " tl.region rank exceeds the TPU dim4 descriptor ABI";

  const auto *load = region->args[0].as<BufferLoadNode>();
  ICHECK(load) << context << " tl.region must start with a BufferLoad marker";
  const size_t rank = region->args.size() - 2;
  const Buffer &buffer = load->buffer;
  ICHECK_EQ(load->indices.size(), rank)
      << context << " tl.region rank must match its BufferLoad indices";
  ICHECK_EQ(buffer->shape.size(), rank)
      << context << " tl.region rank must match its logical Buffer rank";
  ICHECK_EQ(load->dtype, buffer->dtype)
      << context << " BufferLoad marker dtype disagrees with its Buffer";

  const int64_t *access_mask = as_const_int(region->args[1]);
  ICHECK(access_mask && *access_mask == expected_access_mask)
      << context << " tl.region requires access mask " << expected_access_mask
      << ", got "
      << (access_mask ? std::to_string(*access_mask) : "a dynamic value");
  arith::Analyzer analyzer;
  for (size_t axis = 0; axis < rank; ++axis) {
    PrimExpr min = analyzer.Simplify(load->indices[axis]);
    ICHECK(is_zero(min)) << context
                         << " must cover the whole Buffer from zero; axis "
                         << axis << " has minimum " << min;
    PrimExpr extent = analyzer.Simplify(region->args[axis + 2]);
    PrimExpr buffer_extent = analyzer.Simplify(buffer->shape[axis]);
    ICHECK(StructuralEqual()(extent, buffer_extent))
        << context << " must cover the whole Buffer; axis " << axis
        << " extent " << extent << " differs from Buffer extent "
        << buffer_extent;
  }

  ICHECK(is_zero(buffer->elem_offset) && buffer->strides.empty() &&
         buffer->axis_separators.empty() &&
         buffer->buffer_type == BufferType::kDefault)
      << context
      << " requires a canonical zero-offset contiguous Buffer descriptor";
  const std::string scope = buffer.scope();
  const bool is_local = tl::tpuv7::IsLocalMemoryScope(scope);
  ICHECK(is_local || scope == "global")
      << context << " has unsupported Buffer scope " << scope;
  ICHECK(allow_matrix || scope != "local.matrix")
      << context
      << " uses local.matrix storage, which is reserved for FP32 "
         "GEMM and its global transfers";

  const VarNode *data_var = buffer->data.get();
  ICHECK(data_var && compiler_descriptor_vars_.count(data_var))
      << context
      << " does not reference a compiler-owned TPU descriptor data Var";
  auto dtype_it = descriptor_dtype_.find(data_var);
  auto rank_it = descriptor_rank_.find(data_var);
  auto shape_it = descriptor_shape4_.find(data_var);
  auto element_count_it = descriptor_element_count_.find(data_var);
  ICHECK(dtype_it != descriptor_dtype_.end() &&
         rank_it != descriptor_rank_.end() &&
         shape_it != descriptor_shape4_.end() &&
         element_count_it != descriptor_element_count_.end())
      << context << " has incomplete compiler-owned descriptor metadata";
  ICHECK_EQ(buffer->dtype, dtype_it->second)
      << context << " Buffer dtype " << buffer->dtype
      << " disagrees with descriptor dtype " << dtype_it->second;
  ICHECK_EQ(rank, rank_it->second)
      << context << " logical Buffer rank disagrees with its descriptor owner";

  const auto logical_shape4 =
      tl::tpuv7::NormalizeLocalShape(buffer->shape, context.c_str());
  ICHECK_EQ(logical_shape4.size(), shape_it->second.size());
  ICHECK(std::equal(logical_shape4.begin(), logical_shape4.end(),
                    shape_it->second.begin()))
      << context
      << " logical Buffer shape disagrees with its descriptor owner; Buffer "
         "aliases/views must preserve the exact rank, shape, and dtype";
  ICHECK_EQ(tl::tpuv7::DescriptorElementCount(logical_shape4, context.c_str()),
            element_count_it->second)
      << context
      << " descriptor element count disagrees with its logical shape";

  std::string descriptor;
  if (is_local) {
    auto local_it = var_idmap_.find(data_var);
    ICHECK(buffer_addrs_.count(data_var) && local_it != var_idmap_.end())
        << context << " is not owned by a live local-memory allocation";
    auto allocation_scope = alloc_storage_scope_.find(data_var);
    ICHECK(allocation_scope != alloc_storage_scope_.end() &&
           allocation_scope->second == scope)
        << context << " logical Buffer scope " << scope
        << " disagrees with its allocation owner scope "
        << (allocation_scope == alloc_storage_scope_.end()
                ? std::string("<missing>")
                : allocation_scope->second);
    descriptor = local_it->second;
  } else {
    ICHECK(!buffer_addrs_.count(data_var))
        << context << " global Buffer unexpectedly owns an LMEM address";
    auto global_it = global_buffer_descriptor_.find(data_var);
    ICHECK(global_it != global_buffer_descriptor_.end())
        << context << " is not a global kernel Buffer descriptor";
    descriptor = global_it->second;
  }

  SemanticTensorOperand operand;
  operand.data_var = data_var;
  operand.descriptor = std::move(descriptor);
  operand.dtype = dtype_it->second;
  operand.shape4 = shape_it->second;
  operand.scope = scope;
  operand.rank = rank;
  operand.is_local = is_local;
  return operand;
}

const std::vector<int> &
CodeGenTileLangTPU::DescriptorShape4(const VarNode *data_var,
                                     const std::string &context) const {
  ICHECK(data_var) << context << " requires a buffer data Var";
  auto shape_it = descriptor_shape4_.find(data_var);
  ICHECK(shape_it != descriptor_shape4_.end())
      << context << " has no compiler-owned dim4 descriptor shape";
  return shape_it->second;
}

static inline std::string Dim4Initializer(const std::vector<int> &values) {
  ICHECK_EQ(values.size(), 4U);
  std::string ret = "{";
  for (int value : values) {
    ret += std::to_string(value) + ", ";
  }
  ret[ret.size() - 2] = '}';
  return ret;
}

static inline std::string TargetDTypeName(DataType dtype) {
  if (dtype == DataType::Float(32)) {
    return "DT_FP32";
  } else if (dtype == DataType::Float(16)) {
    return "DT_FP16";
  } else if (dtype == DataType::BFloat(16)) {
    return "DT_BFP16";
  } else if (dtype.is_e5m2_float8()) {
    return "DT_FP8E5M2";
  } else if (dtype.is_e4m3_float8()) {
    return "DT_FP8E4M3";
  } else if (dtype == DataType::UInt(32)) {
    return "DT_UINT32";
  } else if (dtype == DataType::Int(32)) {
    return "DT_INT32";
  } else if (dtype == DataType::UInt(16)) {
    return "DT_UINT16";
  } else if (dtype == DataType::Int(16)) {
    return "DT_INT16";
  } else if (dtype == DataType::UInt(8)) {
    return "DT_UINT8";
  } else if (dtype == DataType::Int(8)) {
    return "DT_INT8";
  }
  LOG(FATAL) << "Unsupported dtype " << dtype;
  return "DT_FP32";
}

static inline int TargetDTypeBytes(DataType dtype) {
  if (dtype == DataType::Float(32) || dtype == DataType::UInt(32) ||
      dtype == DataType::Int(32)) {
    return 4;
  } else if (dtype == DataType::Float(16) || dtype == DataType::BFloat(16) ||
             dtype == DataType::UInt(16) || dtype == DataType::Int(16)) {
    return 2;
  } else if (dtype.is_e5m2_float8() || dtype.is_e4m3_float8() ||
             dtype == DataType::UInt(8) || dtype == DataType::Int(8)) {
    return 1;
  }
  LOG(FATAL) << "Unsupported dtype " << dtype;
  return 0;
}

inline int GetIntImmValueForDim4(const PrimExpr &expr, const char *context) {
  auto *imm = expr.as<IntImmNode>();
  ICHECK(imm) << context << " expects a compile-time integer dimension";
  return static_cast<int>(
      tl::tpuv7::ValidateDescriptorDim(imm->value, context));
}

inline std::vector<int> LowerDimValuesToDim4(const std::vector<int> &dims) {
  int rank = dims.size();
  ICHECK(rank >= 1 && rank <= 4)
      << "Only support rank 1 to 4, but got " << rank;
  std::vector<int> dim4 = {1, 1, 1, 1};
  if (rank == 1) {
    dim4[3] = dims[0];
  } else if (rank == 2) {
    dim4[1] = dims[0];
    dim4[3] = dims[1];
  } else if (rank == 3) {
    dim4[0] = dims[0];
    dim4[1] = dims[1];
    dim4[3] = dims[2];
  } else {
    for (int i = 0; i < 4; i++) {
      dim4[i] = dims[i];
    }
  }
  return dim4;
}

inline std::vector<int> LowerRegionToDim4(const Array<Range> &ranges) {
  int rank = ranges.size();
  std::vector<int> dims;
  dims.reserve(rank);
  for (const auto &range : ranges) {
    dims.push_back(
        GetIntImmValueForDim4(range->extent, "TileLang TPU copy region"));
  }
  return LowerDimValuesToDim4(dims);
}

inline std::vector<int> LowerGlobalShapeToDim4(const Array<PrimExpr> &shape) {
  int rank = shape.size();
  std::vector<int> dims;
  dims.reserve(rank);
  for (const auto &dim : shape) {
    dims.push_back(GetIntImmValueForDim4(dim, "TileLang TPU global tensor"));
  }
  return LowerDimValuesToDim4(dims);
}

inline std::vector<int> StrideIndicesForRank(int rank) {
  if (rank == 4) {
    return {0, 1, 2, 3};
  } else if (rank == 3) {
    return {0, 1, 3};
  } else if (rank == 2) {
    return {1, 3};
  } else if (rank == 1) {
    return {3};
  }
  LOG(FATAL) << "Unsupported region dims: " << rank;
  return {};
}

void CodeGenTileLangTPU::VisitExpr_(const CallNode *op, std::ostream &os) {
  // Capture actual emitted fragments, including late implicit configuration.
  // A local scope pairs the event with the original semantic call even on the
  // many early-return paths below. No second codegen or global callback state.
  struct ObservationScope {
    std::function<void()> finish;
    ~ObservationScope() noexcept(false) {
      if (finish && std::uncaught_exceptions() == 0) finish();
    }
  } observation;
  if (rv_explain_ && op->op.same_as(builtin::call_extern()) &&
      !op->args.empty() && op->args[0].as<StringImmNode>()) {
    const std::string previous = rv_task_id_;
    const std::string operation = op->args[0].as<StringImmNode>()->value;
    rv_task_id_ = rv_function_ + "/t" + std::to_string(rv_task_index_++);
    const size_t start = stream.str().size();
    if (rv_order_) rv_order_offset_ = start;
    observation.finish = [this, previous, operation, start]() {
      if (rv_order_) {
        FinishOrderedTask();
        rv_task_id_ = previous;
        return;
      }
      if (rv_reference_) {
        PrintIndent();
        stream << "rvt_sync_i(0xdeadbeef, 0);\n";
      }
      RecordRVEvent({{"kind", "operation"}, {"operation", operation},
                     {"emitted_c", stream.str().substr(start)}});
      if (rv_shadow_) EmitRVShadowWaits();
      if (rv_draft_) {
        if (rv_draft_events_.size() != 6U || std::string(rv_draft_events_[2].at("rule")) == "rvt-model-loop-tail-elision-v1")
          EmitRVDraftWait((rv_task_index_ - 1) * 3 + 2);
        else if (rv_task_index_ == 1) EmitRVDraftWait(2);
      }
      rv_task_id_ = previous;
    };
  }

  auto handle_elementwise = [&, this](const std::string &operation) {
    ICHECK_EQ(op->args.size(), 4U)
        << "tl.tpu." << operation << " expects dst, lhs, and rhs";
    const std::string prefix = "tl.tpu." + operation;
    auto dst_operand =
        ParseWholeBufferRegion(op->args[1], prefix + " output", 2);
    auto src0_operand = ParseWholeBufferRegion(op->args[2], prefix + " lhs", 1);
    auto src1_operand = ParseWholeBufferRegion(op->args[3], prefix + " rhs", 1);
    ICHECK(dst_operand.is_local && src0_operand.is_local &&
           src1_operand.is_local)
        << "TileLang TPU " << operation
        << " operands must all have compiler-owned local descriptors";
    const auto &dst = dst_operand.descriptor;
    const auto &src0 = src0_operand.descriptor;
    const auto &src1 = src1_operand.descriptor;
    ICHECK_EQ(dst_operand.rank, 2U)
        << "TileLang TPU " << operation << " requires rank-2 output";
    ICHECK_EQ(src0_operand.rank, 2U)
        << "TileLang TPU " << operation << " requires rank-2 lhs";
    ICHECK_EQ(src1_operand.rank, 2U)
        << "TileLang TPU " << operation << " requires rank-2 rhs";
    const std::vector<int> dst_shape = {dst_operand.shape4[1],
                                        dst_operand.shape4[3]};
    const std::vector<int> src0_shape = {src0_operand.shape4[1],
                                         src0_operand.shape4[3]};
    const std::vector<int> src1_shape = {src1_operand.shape4[1],
                                         src1_operand.shape4[3]};
    DataType dst_dtype = dst_operand.dtype;
    DataType src0_dtype = src0_operand.dtype;
    DataType src1_dtype = src1_operand.dtype;
    ICHECK(dst_dtype == src0_dtype && dst_dtype == src1_dtype)
        << "TileLang TPU " << operation
        << " requires matching input/output dtypes";
    const bool is_fp8 =
        dst_dtype.is_e4m3_float8() || dst_dtype.is_e5m2_float8();
    if (is_fp8) {
      ICHECK(operation != "div")
          << "TileLang TPU " << operation
          << " has no validated FP8 instruction contract";
    } else {
      ICHECK(dst_dtype == DataType::Float(16) ||
             dst_dtype == DataType::BFloat(16) ||
             dst_dtype == DataType::Float(32))
          << "TileLang TPU floating-point " << operation
          << " only supports FP16, BF16, or FP32";
    }
    ICHECK(dst_shape == src0_shape)
        << "TileLang TPU " << operation
        << " requires output and lhs shapes to match";
    ICHECK(src1_shape == dst_shape ||
           (src1_shape[0] == dst_shape[0] && src1_shape[1] == 1))
        << "TileLang TPU " << operation
        << " only supports an equal rhs shape or W-dimension broadcast";
    if (target_programming_model_ == "tpukernel") {
      EmitTPUKernelElementwise(operation, dst, src0, src1, dst_dtype,
                               src0_shape, src1_shape);
    } else {
      EmitRVElementwise(operation, dst, src0, src1, dst_dtype, src0_dtype,
                        src1_dtype, dst_shape, src0_shape, src1_shape);
    }
  };
  std::vector<std::string> inst;
  if (op->op.same_as(builtin::call_pure_extern())) {
    LOG(FATAL) << "tir.call_pure_extern has no TPU semantic ABI; use a "
                  "side-effecting compiler-owned tl.tpu.* or tl.tpukernel.* "
                  "operation, or an isolated raw rvt_* call_extern on the RV "
                  "programming model";
  } else if (op->op.same_as(builtin::call_extern())) {
    ICHECK(!op->args.empty())
        << "TPU call_extern requires a compile-time function name";
    const auto *op_name_node = op->args[0].as<StringImmNode>();
    ICHECK(op_name_node) << "TPU call_extern function name must be a StringImm";
    std::string op_name = op_name_node->value;
    if (rv_shadow_) {
      RV_SHADOW_REQUIRE(op_name == "tl.tpu.copy" || (rv_shadow_mixed_ && op_name == rv_binary_));
      RV_SHADOW_REQUIRE_LT(rv_shadow_cursor_ + 1, rv_shadow_events_.size());
      const auto& e = rv_shadow_events_[rv_shadow_cursor_];
      RV_SHADOW_REQUIRE_EQ(std::string(e.at("kind")), "configure");
      size_t n = ShadowIndex(e.at("source_ordinal"), rv_shadow_calls_.size());
      RV_SHADOW_REQUIRE(rv_shadow_calls_[n].get() == op);
      RV_SHADOW_REQUIRE_EQ(ShadowIndex(e.at("node_index"), 32), static_cast<size_t>(rv_task_index_ - 1));
      if (rv_shadow_synthetic_tr_) {
        rv_shadow_load_tr_ = static_cast<int>(ShadowIndex(e.at("load_tr"), 32));
        if (rv_order_ && rv_task_index_ - 1 != rv_rename_rank_ &&
            (!rv_subset_ || rv_order_waits_.at(rv_task_index_ - 1) >= 0))
          rv_shadow_load_tr_ = 9;
      }
      rv_shadow_cursor_ += 2;
    }
    if (rv_draft_) {
      ICHECK_EQ(op_name, "tl.tpu.copy") << "RV lowering draft supports Copy only";
      ICHECK_LE(rv_task_index_, 2);
      const size_t i = (rv_task_index_ - 1) * 3;
      const bool loop = rv_draft_events_.size() != 6U ||
          std::string(rv_draft_events_[2].at("rule")) == "rvt-model-loop-tail-elision-v1";
      ICHECK_EQ(std::string(rv_draft_events_[i].at(loop ? "origin" : "task")), rv_task_id_);
      ICHECK_EQ(std::string(rv_draft_events_[i + 1].at(loop ? "origin" : "task")), rv_task_id_);
    }
    ICHECK(op_name.rfind("ppl.", 0) != 0)
        << "The internal ppl.* TIR ABI has been removed; use tl.tpu.* for "
           "portable core operations or tl.tpukernel.* for TPU-Kernel-only "
           "operations. Found "
        << op_name;
    ICHECK(op_name.rfind("tpu_", 0) != 0)
        << "Raw tpu_* call_extern is not a supported TileLang ABI. Use a "
           "typed tl.tpukernel.* semantic operation so ownership, memory "
           "effects, dtype constraints, and chip support can be validated. "
           "Found "
        << op_name;
    const bool has_rvt_prefix = op_name.rfind("rvt_", 0) == 0;
    ICHECK(!has_rvt_prefix || IsValidRawRVTSymbol(op_name))
        << "Raw RVT extern name must be a C identifier beginning with rvt_; "
           "got "
        << op_name;
    const bool is_tpukernel_extern = op_name.rfind("tl.tpukernel.", 0) == 0;
    const bool is_rvt_extern = has_rvt_prefix;
    const bool is_portable_tpu_op = op_name.rfind("tl.tpu.", 0) == 0;
    if (is_portable_tpu_op) {
      const bool is_supported_portable_op =
          op_name == "tl.tpu.copy" || op_name == "tl.tpu.fill" ||
          op_name == "tl.tpu.gemm" || op_name == "tl.tpu.add" ||
          op_name == "tl.tpu.sub" || op_name == "tl.tpu.mul" ||
          op_name == "tl.tpu.div" || op_name == "tl.tpu.max" ||
          op_name == "tl.tpu.add_scalar" || op_name == "tl.tpu.mul_scalar" ||
          op_name == "tl.tpu.rsqrt" || op_name == "tl.tpu.reduce_sum" ||
          op_name == "tl.tpu.reduce_max" || op_name == "tl.tpu.exp" ||
          op_name == "tl.tpu.dq2" || op_name == "tl.tpu.scatter" ||
          op_name == "tl.tpu.scatter_add" || op_name == "tl.tpu.topk" ||
          op_name == "tl.tpu.embedding" || op_name == "tl.tpu.gather";
      ICHECK(is_supported_portable_op)
          << "Unknown backend-neutral TPU operation " << op_name;
      ICHECK_EQ(rvt_direct_call_count_, 0)
          << "Portable TPU operations cannot share a kernel with opaque raw "
             "RVT calls";
      ++canonical_tpu_op_count_;
      if (target_programming_model_ == "rv") {
        uses_rvt_api_ = true;
      } else {
        uses_tpukernel_api_ = true;
      }
    }
    if (is_tpukernel_extern) {
      ICHECK_EQ(target_programming_model_, "tpukernel")
          << "TPU-Kernel extern " << op_name
          << " requires target tpu-programming-model=tpukernel";
      ICHECK_EQ(rvt_direct_call_count_, 0)
          << "Raw RVT rvt_* calls cannot share a kernel with TPU-Kernel calls; "
          << "their descriptor and command-stream ownership models are "
             "distinct.";
      ++tpukernel_extern_count_;
      uses_tpukernel_api_ = true;
    }
    if (op_name == "tl.tpukernel.parallel_start") {
      ICHECK_EQ(op->args.size(), 1U)
          << "TPU-Kernel parallel_start takes no operands";
      ICHECK_EQ(tpukernel_parallel_depth_, 0)
          << "nested TPU-Kernel parallel command groups are unsupported";
      tpukernel_parallel_depth_ = 1;
      stream << "tpu_parallel_start();\n";
    } else if (op_name == "tl.tpukernel.parallel_end") {
      ICHECK_EQ(op->args.size(), 1U)
          << "TPU-Kernel parallel_end takes no operands";
      ICHECK_EQ(tpukernel_parallel_depth_, 1)
          << "TPU-Kernel parallel_end has no matching start";
      tpukernel_parallel_depth_ = 0;
      stream << "tpu_parallel_end();\n";
    } else if (op_name == "tl.tpu.copy") {
      ICHECK_EQ(op->args.size(), 3U)
          << op_name
          << " expects exactly one source and one destination region";
      tl::BufferMap buffer_map;
      auto parse_copy_region = [&](const PrimExpr &expr,
                                   const char *operand_name,
                                   int expected_access_mask) {
        const auto *region = expr.as<CallNode>();
        ICHECK(region && region->op.same_as(tl::RegionOp::Get()))
            << op_name << " " << operand_name
            << " must be a canonical tl.region descriptor";
        ICHECK(region->dtype.is_handle())
            << op_name << " " << operand_name
            << " tl.region must have handle dtype";
        ICHECK_GE(region->args.size(), 3U)
            << op_name << " " << operand_name
            << " region must contain a BufferLoad, access mask, and extent";
        const auto *load = region->args[0].as<BufferLoadNode>();
        ICHECK(load) << op_name << " " << operand_name
                     << " region must start with a BufferLoad marker";
        const size_t rank = region->args.size() - 2;
        ICHECK_GE(rank, 1U);
        ICHECK_LE(rank, 4U)
            << op_name << " " << operand_name
            << " region rank exceeds the TPU dim4 descriptor ABI";
        ICHECK_EQ(load->indices.size(), rank)
            << op_name << " " << operand_name
            << " region extent rank must match its BufferLoad indices";
        for (size_t axis = 0; axis < rank; ++axis) {
          const auto *ramp = load->indices[axis].as<RampNode>();
          if (!ramp) {
            continue;
          }
          const int64_t *stride = as_const_int(ramp->stride);
          ICHECK(stride && *stride == 1)
              << op_name << " " << operand_name << " axis " << axis
              << " Ramp must have unit stride because TPU copy descriptors "
                 "represent contiguous regions";
          const int64_t *lanes = as_const_int(ramp->lanes);
          const int64_t *extent = as_const_int(region->args[axis + 2]);
          ICHECK(lanes && extent && *lanes == *extent)
              << op_name << " " << operand_name << " axis " << axis
              << " Ramp lane count must equal its explicit region extent";
        }
        const int64_t *access_mask = as_const_int(region->args[1]);
        ICHECK(access_mask && *access_mask == expected_access_mask)
            << op_name << " " << operand_name << " region requires access mask "
            << expected_access_mask;
        return tl::RegionOp(region->args, buffer_map);
      };
      auto check_copy_bounds = [&, this](const tir::Buffer &buffer,
                                         const Array<Range> &ranges,
                                         const char *operand_name) {
        ICHECK_EQ(ranges.size(), buffer->shape.size())
            << op_name << " " << operand_name << " rank mismatch: region rank "
            << ranges.size() << ", buffer rank " << buffer->shape.size();
        arith::Analyzer analyzer;
        for (const auto &loop_range : loop_var_ranges_) {
          analyzer.Bind(loop_range.first, loop_range.second);
        }
        for (size_t i = 0; i < ranges.size(); ++i) {
          const Range &range = ranges[i];
          PrimExpr raw_min = range->min;
          PrimExpr min =
              raw_min.as<RampNode>() ? raw_min.as<RampNode>()->base : raw_min;
          min = analyzer.Simplify(min);
          PrimExpr upper = analyzer.Simplify(min + range->extent);
          PrimExpr shape_dim = buffer->shape[i];
          bool lower_ok =
              analyzer.CanProve(min >= make_const(min.dtype(), 0),
                                arith::ProofStrength::kSymbolicBound);
          bool upper_ok = analyzer.CanProve(
              upper <= shape_dim, arith::ProofStrength::kSymbolicBound);
          ICHECK(lower_ok && upper_ok)
              << op_name << " " << operand_name
              << " region may be out of bounds "
              << "for buffer " << buffer->name << " at dim " << i
              << ": min=" << min << ", extent=" << range->extent
              << ", upper=" << upper << ", shape_dim=" << shape_dim
              << ". Portable TPU copy has no implicit tail masking; make "
              << "the tile divide the static shape or add explicit tail "
              << "handling in the frontend.";
        }
      };
      auto range_min_base = [](const Range &range) {
        if (const RampNode *ramp = range->min.as<RampNode>()) {
          return ramp->base;
        }
        return range->min;
      };
      auto process_copy = [&, this](const tl::RegionOp &src,
                                    const Array<Range> &src_ranges,
                                    const char *operand_name)
          -> std::tuple<std::string, std::string, std::string> {
        auto src_buffer = src.GetBuffer();
        const std::string scope = src_buffer.scope();
        const bool is_local = tl::tpuv7::IsLocalMemoryScope(scope);
        const bool is_global = scope == "global";
        ICHECK(is_local || is_global)
            << "Unsupported " << op_name << " buffer scope: " << scope
            << "; expected global or one of shared, shared.dyn, local, "
               "local.fragment, local.matrix";
        ICHECK(is_zero(src_buffer->elem_offset))
            << op_name << " " << operand_name
            << " Buffer elem_offset is unsupported; construct an explicit "
               "tl.tpu.copy region over the canonical tensor descriptor";
        ICHECK(src_buffer->strides.empty())
            << op_name << " " << operand_name
            << " Buffer has explicit strides that are not represented by the "
               "TPU tensor descriptor ABI";
        ICHECK(src_buffer->axis_separators.empty())
            << op_name << " " << operand_name
            << " Buffer axis separators are not supported by TPU descriptors";
        ICHECK_EQ(src_buffer->buffer_type, BufferType::kDefault)
            << op_name << " " << operand_name
            << " requires a default contiguous Buffer, not an auto-broadcast "
               "view";

        std::string src_id;
        if (is_global) {
          auto descriptor_it =
              global_buffer_descriptor_.find(src_buffer->data.get());
          ICHECK(descriptor_it != global_buffer_descriptor_.end())
              << op_name << " " << operand_name << " buffer "
              << src_buffer->name << " is not a global kernel parameter";
          src_id = descriptor_it->second;
        } else {
          const auto *data_var = src_buffer->data.get();
          auto local_it = var_idmap_.find(data_var);
          ICHECK(buffer_addrs_.count(data_var) && local_it != var_idmap_.end())
              << op_name << " " << operand_name << " buffer "
              << src_buffer->name
              << " has local scope but no compiler-owned LMEM descriptor";
          auto allocation_scope = alloc_storage_scope_.find(data_var);
          ICHECK(allocation_scope != alloc_storage_scope_.end() &&
                 allocation_scope->second == scope)
              << op_name << " " << operand_name << " logical Buffer scope "
              << scope << " disagrees with its allocation owner scope "
              << (allocation_scope == alloc_storage_scope_.end()
                      ? std::string("<missing>")
                      : allocation_scope->second);
          src_id = local_it->second;
        }
        auto dtype_it = descriptor_dtype_.find(src_buffer->data.get());
        auto rank_it = descriptor_rank_.find(src_buffer->data.get());
        ICHECK(dtype_it != descriptor_dtype_.end())
            << op_name << " " << operand_name
            << " has no compiler-owned descriptor dtype";
        ICHECK(rank_it != descriptor_rank_.end() &&
               rank_it->second == src_buffer->shape.size())
            << op_name << " " << operand_name
            << " Buffer view rank disagrees with its compiler-owned tensor "
               "descriptor; rank-changing aliases/views are not supported";
        ICHECK_EQ(src_buffer->dtype, dtype_it->second)
            << op_name << " " << operand_name << " buffer dtype "
            << src_buffer->dtype << " disagrees with its compiler-owned "
            << "descriptor dtype " << dtype_it->second;
        const auto declared_shape4 = tl::tpuv7::NormalizeLocalShape(
            src_buffer->shape, "TileLang TPU copy buffer");
        const auto &owned_shape = DescriptorShape4(src_buffer->data.get(),
                                                   "TileLang TPU copy buffer");
        ICHECK(std::equal(declared_shape4.begin(), declared_shape4.end(),
                          owned_shape.begin(), owned_shape.end()))
            << op_name << " " << operand_name
            << " Buffer view shape disagrees with its compiler-owned tensor "
               "descriptor; shape-changing aliases/views are not supported";
        if (is_local && src_ranges.size() >= 2U) {
          const size_t c_axis = src_ranges.size() == 2U ? 0U : 1U;
          PrimExpr c_min =
              arith::Analyzer().Simplify(range_min_base(src_ranges[c_axis]));
          ICHECK(is_zero(c_min))
              << op_name << " " << operand_name
              << " local C-axis minimum must be zero; TPUv7 channels map "
                 "across NPU lanes and cannot use a linear LMEM byte offset";
        }
        if (scope == "local.matrix") {
          ICHECK_EQ(src_ranges.size(), src_buffer->shape.size());
          arith::Analyzer matrix_analyzer;
          for (size_t axis = 0; axis < src_ranges.size(); ++axis) {
            ICHECK(is_zero(
                matrix_analyzer.Simplify(range_min_base(src_ranges[axis]))))
                << op_name
                << " local.matrix transfers must cover the whole "
                   "matrix from zero";
            ICHECK(StructuralEqual()(
                matrix_analyzer.Simplify(src_ranges[axis]->extent),
                matrix_analyzer.Simplify(src_buffer->shape[axis])))
                << op_name
                << " local.matrix transfers must cover the whole matrix";
          }
        }
        check_copy_bounds(src_buffer, src_ranges, operand_name);
        std::string new_src_var =
            name_supply_->FreshName(src_buffer->data->name_hint);
        std::string src_shape = Dim4Initializer(LowerRegionToDim4(src_ranges));

        std::string dtype = TargetDTypeName(src_buffer->dtype);
        int bytes_size = TargetDTypeBytes(src_buffer->dtype);
        if (is_global) {
          auto stride_it = buffer_stride.find(src_id);
          ICHECK(stride_it != buffer_stride.end() &&
                 stride_it->second.size() == 4U)
              << "buffer_stride not initialized for global buffer: "
              << src_buffer->name;
          const auto &strides = stride_it->second;
          std::string src_strides = Dim4Initializer(strides);

          std::string min_expr;
          std::vector<int> stride_idx = StrideIndicesForRank(src_ranges.size());

          for (size_t i = 0; i < src_ranges.size(); i++) {
            auto sr = src_ranges[i];
            const PrimExpr &e = sr->min;
            std::string idx_str;
            if (const RampNode *ramp = e.as<RampNode>()) {
              idx_str = PrintExpr(ramp->base);
            } else {
              idx_str = PrintExpr(e);
            }
            min_expr += "(" + idx_str + ") * " +
                        std::to_string(strides[stride_idx[i]]) + "+";
          }
          min_expr[min_expr.size() - 1] = ' ';
          min_expr = "(" + min_expr + ")" + " * " + std::to_string(bytes_size);
          inst.push_back("__tilelang_tpu_tensor_info " + new_src_var +
                         " = {.shape = " + src_shape + ", .stride = " +
                         src_strides + ", .addr = " + src_id + ".addr + " +
                         min_expr + ", .default_stride = false};\n");
        } else if (is_local) {
          const std::string &parent_var = src_id;
          std::string min_expr;
          std::vector<std::string> strides = {
              parent_var + ".stride.n", parent_var + ".stride.c",
              parent_var + ".stride.h", parent_var + ".stride.w"};
          std::vector<int> stride_idx = StrideIndicesForRank(src_ranges.size());
          for (size_t i = 0; i < src_ranges.size(); i++) {
            auto sr = src_ranges[i];
            const PrimExpr &e = sr->min;
            std::string idx_str;
            if (const RampNode *ramp = e.as<RampNode>()) {
              idx_str = PrintExpr(ramp->base);
            } else {
              idx_str = PrintExpr(e);
            }
            min_expr += "(" + idx_str + ") * " + strides[stride_idx[i]] + "+";
          }
          min_expr[min_expr.size() - 1] = ' ';
          min_expr = "(" + min_expr + ")" + " * " + std::to_string(bytes_size);
          inst.push_back(
              "__tilelang_tpu_tensor_info " + new_src_var +
              " = {.shape = " + src_shape + ", .stride = " + parent_var +
              ".stride, .addr = " + parent_var + ".addr + " + min_expr +
              ", .default_stride = " + parent_var + ".default_stride};\n");
        }
        return std::make_tuple(new_src_var, scope, dtype);
      };
      tl::RegionOp src = parse_copy_region(op->args[1], "src", 1);
      tl::RegionOp dst = parse_copy_region(op->args[2], "dst", 2);

      auto emit_copy_for_ranges = [&](const Array<Range> &src_ranges,
                                      const Array<Range> &dst_ranges) {
        const auto src_shape4 = LowerRegionToDim4(src_ranges);
        const auto dst_shape4 = LowerRegionToDim4(dst_ranges);
        ICHECK(src_shape4 == dst_shape4)
            << op_name
            << " requires source and destination regions to have "
               "the same normalized N/C/H/W extents; source="
            << Dim4Initializer(src_shape4)
            << ", destination=" << Dim4Initializer(dst_shape4);
        auto [src_var_id, src_scope, src_dtype] =
            process_copy(src, src_ranges, "src");
        auto [dst_var_id, dst_scope, dst_dtype] =
            process_copy(dst, dst_ranges, "dst");
        auto is_fp8 = [](const std::string &dtype) {
          return dtype == "DT_FP8E4M3" || dtype == "DT_FP8E5M2";
        };
        if (is_fp8(src_dtype) || is_fp8(dst_dtype)) {
          const bool same_format = src_dtype == dst_dtype;
          auto is_base_float = [](const std::string &dtype) {
            return dtype == "DT_FP16" || dtype == "DT_BFP16" ||
                   dtype == "DT_FP32";
          };
          const bool float_conversion =
              (is_fp8(src_dtype) && is_base_float(dst_dtype)) ||
              (is_base_float(src_dtype) && is_fp8(dst_dtype));
          ICHECK(same_format || float_conversion)
              << op_name
              << " FP8 supports same-format transport and conversion to or "
                 "from FP16, BF16, or FP32 only";
        }
        // Region descriptors must be declared before either backend emits an
        // instruction that references them.
        for (const auto &declaration : inst) {
          PrintIndent();
          stream << declaration;
        }
        inst.clear();
        const bool src_is_global = src_scope == "global";
        const bool dst_is_global = dst_scope == "global";
        const bool matrix_copy =
            src_scope == "local.matrix" || dst_scope == "local.matrix";
        if (matrix_copy) {
          ICHECK(src_dtype == "DT_FP32" && dst_dtype == "DT_FP32")
              << op_name << " matrix layout currently supports FP32 only";
          ICHECK(src_is_global != dst_is_global)
              << op_name
              << " matrix layout supports only global-to-local or "
                 "local-to-global transfers";
          ICHECK_EQ(src_ranges.size(), 2U)
              << op_name << " matrix layout requires rank-2 regions";
          const auto rows = src_shape4[1];
          const auto cols = src_shape4[3];
          if (target_programming_model_ == "rv") {
            EmitRVMatrixCopy(src_var_id, src_is_global, dst_var_id,
                             dst_is_global, DataType::Float(32), rows, cols);
          } else {
            EmitTPUKernelMatrixCopy(src_var_id, src_is_global, dst_var_id,
                                    dst_is_global, DataType::Float(32), rows,
                                    cols);
          }
          return;
        }
        if (target_programming_model_ == "rv") {
          EmitRVCopy(src_var_id, src_is_global, src_dtype, dst_var_id,
                     dst_is_global, dst_dtype);
        } else {
          EmitTPUKernelCopy(src_var_id, src_is_global, src_dtype, dst_var_id,
                            dst_is_global, dst_dtype);
        }
      };

      auto src_ranges = src.GetRanges();
      auto dst_ranges = dst.GetRanges();
      // A full [N,C,W] region is represented directly as [N,C,1,W].  The
      // backend DMA instruction understands the lane-distributed C axis; it
      // must not be split by adding a linear LMEM byte offset.  Partial local
      // C slices remain rejected in process_copy because their starting lane
      // is not encoded by the current descriptor ABI.
      emit_copy_for_ranges(src_ranges, dst_ranges);
    } else if (op_name == "tl.tpu.fill") {
      ICHECK_EQ(op->args.size(), 3U)
          << op_name << " expects a destination and floating literal";
      auto destination =
          ParseWholeBufferRegion(op->args[1], op_name + " destination", 2);
      ICHECK(destination.is_local)
          << op_name
          << " destination must have a compiler-owned local descriptor";
      const auto &data_ = destination.descriptor;
      auto dtype = destination.dtype;
      const auto *value_node = op->args[2].as<FloatImmNode>();
      ICHECK(value_node) << op_name << " currently requires a floating literal";
      double value = Downcast<FloatImm>(op->args[2])->value;
      if (target_programming_model_ == "rv") {
        EmitRVFill(data_, dtype, value);
      } else {
        EmitTPUKernelFill(data_, dtype, value);
      }
    } else if (op_name == "tl.tpu.gemm") {
      ICHECK_EQ(op->args.size(), 10U)
          << "tl.tpu.gemm requires the canonical 10-argument ABI, including "
             "an explicit accumulate flag";
      auto a_operand =
          ParseWholeBufferRegion(op->args[1], op_name + " A", 1, true);
      auto b_operand =
          ParseWholeBufferRegion(op->args[2], op_name + " B", 1, true);
      const auto *accumulate_imm = op->args[9].as<IntImmNode>();
      ICHECK(accumulate_imm && accumulate_imm->dtype.is_bool())
          << "tl.tpu.gemm accumulate must be a compile-time boolean";
      bool accumulate = accumulate_imm->value != 0;
      auto c_operand = ParseWholeBufferRegion(op->args[3], op_name + " C",
                                              accumulate ? 3 : 2, true);
      ICHECK(a_operand.is_local && b_operand.is_local && c_operand.is_local)
          << op_name
          << " operands must all have compiler-owned local descriptors";
      ICHECK(c_operand.data_var != a_operand.data_var &&
             c_operand.data_var != b_operand.data_var)
          << op_name
          << " output/accumulator C must use storage distinct from A and B";
      const auto &a_access_data = a_operand.descriptor;
      const auto &b_access_data = b_operand.descriptor;
      const auto &c_access_data = c_operand.descriptor;

      const auto *m_imm = op->args[6].as<IntImmNode>();
      const auto *n_imm = op->args[7].as<IntImmNode>();
      const auto *k_imm = op->args[8].as<IntImmNode>();
      ICHECK(m_imm && n_imm && k_imm)
          << op_name << " M/N/K must be compile-time integers";
      auto M = m_imm->value;
      auto N = n_imm->value;
      auto K = k_imm->value;
      constexpr int64_t kTPUGemmDimLimit =
          static_cast<int64_t>(std::numeric_limits<uint16_t>::max());
      ICHECK_GT(M, 0);
      ICHECK_GT(N, 0);
      ICHECK_GT(K, 0);
      ICHECK_LE(M, kTPUGemmDimLimit)
          << op_name << " M exceeds the TPU GEMM uint16_t limit";
      ICHECK_LE(N, kTPUGemmDimLimit)
          << op_name << " N exceeds the TPU GEMM uint16_t limit";
      ICHECK_LE(K, kTPUGemmDimLimit)
          << op_name << " K exceeds the TPU GEMM uint16_t limit";
      const auto *trans_a_imm = op->args[4].as<IntImmNode>();
      const auto *trans_b_imm = op->args[5].as<IntImmNode>();
      ICHECK(trans_a_imm && trans_a_imm->dtype.is_bool() && trans_b_imm &&
             trans_b_imm->dtype.is_bool())
          << op_name << " transpose flags must be compile-time booleans";
      auto trans_A = trans_a_imm->value != 0;
      auto trans_B = trans_b_imm->value != 0;
      ICHECK_EQ(a_operand.rank, 2U) << op_name << " requires rank-2 A";
      ICHECK_EQ(b_operand.rank, 2U) << op_name << " requires rank-2 B";
      ICHECK_EQ(c_operand.rank, 2U) << op_name << " requires rank-2 C";
      const std::vector<int> a_shape = {a_operand.shape4[1],
                                        a_operand.shape4[3]};
      const std::vector<int> b_shape = {b_operand.shape4[1],
                                        b_operand.shape4[3]};
      const std::vector<int> c_shape = {c_operand.shape4[1],
                                        c_operand.shape4[3]};
      ICHECK_EQ(a_shape[0], trans_A ? K : M)
          << op_name << " A shape disagrees with M/K";
      ICHECK_EQ(a_shape[1], trans_A ? M : K)
          << op_name << " A shape disagrees with M/K";
      ICHECK_EQ(b_shape[0], trans_B ? N : K)
          << op_name << " B shape disagrees with K/N";
      ICHECK_EQ(b_shape[1], trans_B ? K : N)
          << op_name << " B shape disagrees with K/N";
      ICHECK_EQ(c_shape[0], M) << op_name << " C shape disagrees with M/N";
      ICHECK_EQ(c_shape[1], N) << op_name << " C shape disagrees with M/N";

      auto a_dtype = a_operand.dtype;
      auto b_dtype = b_operand.dtype;
      auto c_dtype = c_operand.dtype;
      const bool fp32_gemm = a_dtype == DataType::Float(32);
      if (fp32_gemm) {
        ICHECK(a_operand.scope == "local.matrix" &&
               b_operand.scope == "local.matrix" &&
               c_operand.scope == "local.matrix")
            << op_name << " FP32 operands must use local.matrix storage";
      } else {
        ICHECK(a_operand.scope != "local.matrix" &&
               b_operand.scope != "local.matrix" &&
               c_operand.scope != "local.matrix")
            << op_name << " local.matrix storage is reserved for FP32 GEMM";
      }
      if (target_programming_model_ == "rv") {
        EmitRVGemm(a_access_data, b_access_data, c_access_data, a_dtype,
                   b_dtype, c_dtype, trans_A, trans_B, accumulate, M, N, K);
      } else {
        EmitTPUKernelGemm(a_access_data, b_access_data, c_access_data, a_dtype,
                          b_dtype, c_dtype, trans_A, trans_B, accumulate, M, N,
                          K);
      }
    } else if (op_name == "tl.tpu.sub") {
      handle_elementwise("sub");
    } else if (op_name == "tl.tpu.mul") {
      handle_elementwise("mul");
    } else if (op_name == "tl.tpu.add") {
      handle_elementwise("add");
    } else if (op_name == "tl.tpu.div") {
      handle_elementwise("div");
    } else if (op_name == "tl.tpu.max") {
      handle_elementwise("max");
    } else if (is_tpukernel_extern || is_portable_tpu_op) {
      ICHECK(TryEmitTPUSemantic(op, op_name))
          << "Unknown TPU semantic operation " << op_name;
      if (target_programming_model_ == "rv") {
        // Complete composite uses before the allocator may reuse their LMEM.
        stream << "rvt_sync_i(0xdeadbeef, 0);\n";
      }
    } else {
      ICHECK(is_rvt_extern)
          << "Unknown external call " << op_name
          << " reached TPU codegen; only compiler-owned tl.tpu.*, matching "
             "tl.tpukernel.*, or explicit rvt_* calls are supported";
      ICHECK_EQ(target_programming_model_, "rv")
          << "RVT extern " << op_name
          << " requires target tpu-programming-model=rv";
      ICHECK_EQ(tpukernel_extern_count_, 0)
          << "Raw RVT rvt_* calls cannot share a kernel with TPU-Kernel calls; "
          << "their descriptor and command-stream ownership models are "
             "distinct.";
      ICHECK_EQ(canonical_tpu_op_count_, 0)
          << "Raw RVT rvt_* calls cannot share a kernel with backend-neutral "
             "tl.tpu.* operations; the compiler owns descriptors and lifecycle "
             "for the latter.";
      for (size_t i = 1; i < op->args.size(); ++i) {
        const VarNode *descriptor_var = nullptr;
        PostOrderVisit(op->args[i], [&](const ObjectRef &object) {
          if (const auto *var = object.as<VarNode>()) {
            if (compiler_descriptor_vars_.count(var)) {
              descriptor_var = var;
            }
          }
        });
        ICHECK(!descriptor_var)
            << "Raw RVT extern " << op_name
            << " cannot consume TileLang tensor descriptor Var "
            << descriptor_var->name_hint
            << "; pass user-managed RVT register encodings, or use a "
               "compiler-owned tl.tpu.* operation";
      }
      ++rvt_direct_call_count_;
      uses_rvt_api_ = true;
      uses_opaque_raw_rvt_ = true;
      // Expert RVT calls already carry native C ABI arguments.
      CodeGenC::VisitExpr_(op, os);
    }

  } else if (op->op.same_as(builtin::if_then_else())) {
    // conditional that skips eval if cond evals to false
    const auto *true_var = op->args[1].as<VarNode>();
    const auto *false_var = op->args[2].as<VarNode>();
    const bool true_is_descriptor =
        true_var != nullptr && compiler_descriptor_vars_.count(true_var) != 0;
    const bool false_is_descriptor =
        false_var != nullptr && compiler_descriptor_vars_.count(false_var) != 0;
    ICHECK(!true_is_descriptor && !false_is_descriptor)
        << "A descriptor-valued if_then_else reached TPU codegen, but TPU "
           "residual IR has no contract for selecting tensor descriptors; "
           "select tensor values before lowering instead";
    std::string result = name_supply_->FreshName("condval");
    std::string cond = PrintExpr(op->args[0]);
    this->PrintIndent();
    PrintType(op->dtype, this->stream);
    this->stream << " " << result << ";\n";
    this->PrintIndent();
    this->stream << "if (" << cond << ") {\n";
    {
      int then_scope = this->BeginScope();
      std::string true_val = PrintExpr(op->args[1]);
      this->PrintIndent();
      this->stream << result << " = " << true_val << ";\n";
      this->EndScope(then_scope);
      this->PrintIndent();
      this->stream << "} else {\n";
    }
    {
      int else_scope = this->BeginScope();
      std::string false_val = PrintExpr(op->args[2]);
      this->PrintIndent();
      this->stream << result << " = " << false_val << ";\n";
      this->EndScope(else_scope);
      this->PrintIndent();
      this->stream << "}\n";
    }
    os << result;
  } else {
    CodeGenC::VisitExpr_(op, os);
  }
}

void CodeGenTileLangTPU::VisitStmt_(const LetStmtNode *op) {
  const auto *value_var = op->value.as<VarNode>();
  ICHECK(value_var == nullptr ||
         compiler_descriptor_vars_.count(value_var) == 0)
      << "A tensor descriptor cannot be bound by LetStmt: descriptor "
         "aliases have no shape/address ownership contract in TPU residual IR";
  std::string value = PrintExpr(op->value);
  if (print_ssa_form_) {
    ICHECK(!var_idmap_.count(op->var.get()));
    var_idmap_[op->var.get()] = value;
  } else {
    PrintIndent();
    if (op->var.dtype() == DataType::Handle() &&
        handle_data_type_.count(op->var.get())) {
      PrintType(handle_data_type_.at(op->var.get()), stream);
      stream << "* " << AllocVarID(op->var.get()) << " = (";
      PrintType(handle_data_type_.at(op->var.get()), stream);
      stream << "*)" << value << ";\n";
    } else {
      // Let bindings are scalar/pointer values. Local tensors are represented
      // only by Allocate-owned descriptors, never inferred from name hints.
      PrintType(op->var.dtype(), this->stream);
      this->stream << ' ' << AllocVarID(op->var.get()) << " = " << value
                   << ";\n";
    }
  }
  PrintStmt(op->body);
}

void CodeGenTileLangTPU::VisitStmt_(const AttrStmtNode *op) {
  LOG(FATAL) << "Residual AttrStmt " << op->attr_key
             << " reached TPU source codegen; target passes must consume "
                "attributes instead of silently discarding their semantics";
}

std::string CodeGenTileLangTPU::AllocLocalVarID(const tir::VarNode *v) {
  std::string key = v->name_hint;
  std::string vid = name_supply_->FreshName(key);
  std::replace(vid.begin(), vid.end(), ':', '_');
  std::replace(vid.begin(), vid.end(), '-', '_');
  std::replace(vid.begin(), vid.end(), '.', '_');
  return vid;
}

static inline std::string
Shape4ToDim4Literal(const std::vector<int64_t> &shape) {
  tl::tpuv7::ValidateDescriptorShape4(shape, "TileLang TPU codegen");
  std::ostringstream os;
  os << "{ " << shape[0] << ", " << shape[1] << ", " << shape[2] << ", "
     << shape[3] << "}";
  return os.str();
}

void CodeGenTileLangTPU::VisitStmt_(const AllocateNode *op) {
  ICHECK(is_one(op->condition))
      << "TPU descriptor allocation is unconditional and requires a "
         "compile-time true condition; got "
      << op->condition;
  const tir::VarNode *buffer_var = op->buffer_var.get();
  const std::string storage_scope = tir::GetPtrStorageScope(op->buffer_var);
  ICHECK(tl::tpuv7::IsLocalMemoryScope(storage_scope))
      << "TileLang TPU allocation " << buffer_var->name_hint
      << " has unsupported scope " << storage_scope
      << "; TPU descriptor allocations require one of shared, shared.dyn, "
         "local, local.fragment";
  alloc_storage_scope_[buffer_var] = storage_scope;
  auto old_var_it = var_idmap_.find(buffer_var);
  bool had_old_var = old_var_it != var_idmap_.end();
  std::string old_var_id;
  if (had_old_var) {
    old_var_id = old_var_it->second;
  }
  std::string vid = AllocLocalVarID(buffer_var);
  var_idmap_[buffer_var] = vid;

  auto shape4 =
      tl::tpuv7::NormalizeLocalShape(op->extents, "TileLang TPU codegen");
  std::string bv_shape = Shape4ToDim4Literal(shape4);
  std::string op_dtype = TargetDTypeName(op->dtype);
  this->PrintIndent();
  const std::string address_attr =
      tl::tpuv7::AddressAttrKey(buffer_var->name_hint);
  Optional<PrimExpr> maybe_addr = f_attrs.GetAttr<PrimExpr>(address_attr);
  ICHECK(maybe_addr.defined())
      << "TileLang TPU codegen requires AddressAssign to attach an LMEM byte "
         "address for buffer "
      << buffer_var->name_hint << " as attribute " << address_attr;
  const auto *addr_imm = maybe_addr.value().as<IntImmNode>();
  ICHECK(addr_imm)
      << "TileLang TPU LMEM address must be a compile-time integer for buffer "
      << buffer_var->name_hint;
  int64_t addr = addr_imm->value;
  ICHECK_GE(addr, 0);
  ICHECK_LE(static_cast<uint64_t>(addr),
            static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
      << "RV TR/TPU-Kernel LMEM addresses are limited to 32 bits";
  buffer_addrs_[buffer_var] = addr;
  if (rv_explain_) {
    RecordRVEvent({{"kind", "allocation"}, {"buffer", buffer_var->name_hint},
      {"descriptor", vid}, {"address", std::to_string(addr)},
      {"bytes_per_lane", std::to_string(tl::tpuv7::TpuAlignSizeBytesFromShape4(shape4, op->dtype))},
      {"lanes", std::to_string(tl::tpuv7::kLaneNum)},
      {"alignment", std::to_string(tl::tpuv7::kTensorAlignBytes)},
      {"bank_bytes", std::to_string(tl::tpuv7::kBankSize)},
      {"bank_count", std::to_string(tl::tpuv7::kBankNum)},
      {"layout", "native_shape4_hw_aligned_per_lane"}});
  }

  compiler_descriptor_vars_.insert(buffer_var);
  descriptor_dtype_[buffer_var] = op->dtype;
  descriptor_element_count_[buffer_var] =
      tl::tpuv7::DescriptorElementCount(shape4, "TileLang TPU allocation");
  descriptor_shape4_[buffer_var] = {
      static_cast<int>(shape4[0]), static_cast<int>(shape4[1]),
      static_cast<int>(shape4[2]), static_cast<int>(shape4[3])};
  descriptor_rank_[buffer_var] = op->extents.size();
  stream << "__tilelang_tpu_tensor_info " << vid << " = {.shape = " << bv_shape
         << ", .stride = {0}"
         << ", .addr = " << addr << ", .default_stride = false};\n";
  this->PrintIndent();
  stream << "tpu_aligned_stride(&" << vid << ".stride, 0, &" << vid
         << ".shape, " << op_dtype << ");\n";
  this->PrintStmt(op->body);

  if (had_old_var) {
    var_idmap_[buffer_var] = old_var_id;
  } else {
    var_idmap_.erase(buffer_var);
  }
}

void CodeGenTileLangTPU::VisitStmt_(const AllocateConstNode *op) {
  LOG(FATAL) << "AllocateConst has no TPU descriptor/load contract; introduce "
                "a typed constant-table operation before enabling constant "
                "array source emission";
}

void CodeGenTileLangTPU::VisitStmt_(const CustomizedCodeNode *op) {
  LOG(FATAL) << "CustomizedCode is forbidden at the TPU source boundary: "
                "verbatim source injection bypasses programming-model, "
                "descriptor, and command-lifecycle validation";
}

void CodeGenTileLangTPU::VisitStmt_(const DeclBufferNode *op) {
  const VarNode *data_var = op->buffer->data.get();
  auto dtype_it = descriptor_dtype_.find(data_var);
  auto descriptor_it = var_idmap_.find(data_var);
  ICHECK(dtype_it != descriptor_dtype_.end() &&
         descriptor_it != var_idmap_.end() && buffer_addrs_.count(data_var))
      << "Residual DeclBuffer " << op->buffer->name
      << " does not describe a compiler-owned TPU local allocation";
  ICHECK_EQ(op->buffer->dtype, dtype_it->second)
      << "DeclBuffer " << op->buffer->name << " dtype " << op->buffer->dtype
      << " disagrees with allocation dtype " << dtype_it->second;
  const std::string scope = op->buffer.scope();
  ICHECK(tl::tpuv7::IsLocalMemoryScope(scope))
      << "DeclBuffer " << op->buffer->name
      << " must use a TPU local-memory scope, got " << scope;
  auto allocation_scope = alloc_storage_scope_.find(data_var);
  ICHECK(allocation_scope != alloc_storage_scope_.end() &&
         allocation_scope->second == scope)
      << "DeclBuffer " << op->buffer->name << " scope " << scope
      << " disagrees with its Allocate scope "
      << (allocation_scope == alloc_storage_scope_.end()
              ? std::string("<missing>")
              : allocation_scope->second);
  ICHECK(is_zero(op->buffer->elem_offset) && op->buffer->strides.empty() &&
         op->buffer->axis_separators.empty() &&
         op->buffer->buffer_type == BufferType::kDefault)
      << "DeclBuffer " << op->buffer->name
      << " must be a canonical zero-offset contiguous TPU tensor descriptor";
  const auto declared_shape4 = tl::tpuv7::NormalizeLocalShape(
      op->buffer->shape, "TileLang TPU DeclBuffer");
  auto rank_it = descriptor_rank_.find(data_var);
  ICHECK(rank_it != descriptor_rank_.end() &&
         rank_it->second == op->buffer->shape.size())
      << "DeclBuffer " << op->buffer->name
      << " rank disagrees with its Allocate; rank-changing descriptor views "
         "are not supported";
  const auto &owned_shape =
      DescriptorShape4(data_var, "TileLang TPU DeclBuffer " + op->buffer->name);
  ICHECK(std::equal(declared_shape4.begin(), declared_shape4.end(),
                    owned_shape.begin(), owned_shape.end()))
      << "DeclBuffer " << op->buffer->name
      << " shape disagrees with its Allocate; shape-changing descriptor views "
         "are not supported";
  this->PrintStmt(op->body);
}

void CodeGenTileLangTPU::VisitExpr_(const RampNode *op, std::ostream &os) {
  LOG(FATAL) << "Ramp " << GetRef<PrimExpr>(op)
             << " reached scalar-only TPU codegen";
}

inline void PrintConst(const FloatImmNode *op, std::ostream &os,
                       CodeGenTileLangTPU *p) { // NOLINT(*)
  if (op->dtype.is_bfloat16()) {
    os << "bfloat16_t(";
    FloatImm const_f32 = FloatImm(DataType::Float(32), op->value);
    PrintConst(const_f32.get(), os, p);
    os << ')';
    return;
  }
  switch (op->dtype.bits()) {
  case 64:
  case 32: {
    std::ostringstream temp;
    if (std::isinf(op->value)) {
      if (op->value < 0) {
        temp << "-";
      }
      temp << ((op->dtype.bits() == 32) ? "__builtin_inff()"
                                        : "__builtin_inf()");
    } else if (std::isnan(op->value)) {
      temp << ((op->dtype.bits() == 32) ? "__builtin_nanf(\"\")"
                                        : "__builtin_nan(\"\")");
    } else {
      temp << std::scientific << op->value;
      if (op->dtype.bits() == 32)
        temp << 'f';
    }
    p->MarkConst(temp.str());
    os << temp.str();
    break;
  }
  case 16: {
    os << "half_t" << '(';
    FloatImm const_f32 = FloatImm(DataType::Float(32), op->value);
    PrintConst(const_f32.get(), os, p);
    os << ')';
    break;
  }
  default:
    LOG(FATAL) << "Bad bit-width for float: " << op->dtype << "\n";
  }
}

void CodeGenTileLangTPU::VisitExpr_(const FloatImmNode *op,
                                    std::ostream &os) { // NOLINT(*)
  PrintConst(op, os, this);
}

void CodeGenTileLangTPU::VisitExpr_(const VarNode *op,
                                    std::ostream &os) { // NOLINT(*)
  ICHECK_EQ(compiler_descriptor_vars_.count(op), 0U)
      << "TPU tensor descriptor Var " << op->name_hint
      << " cannot be emitted as a scalar/pointer expression; consume it "
         "through a typed tl.tpu.* or tl.tpukernel.* operand";
  CodeGenC::VisitExpr_(op, os);
}

template <typename T>
inline void PrintBinaryExpr(const T *op, const char *opstr,
                            std::ostream &os, // NOLINT(*)
                            CodeGenC *p) {
  if (op->dtype.lanes() == 1) {
    if (isalpha(opstr[0])) {
      os << opstr << '(';
      p->PrintExpr(op->a, os);
      os << ", ";
      p->PrintExpr(op->b, os);
      os << ')';
    } else {
      os << '(';
      p->PrintExpr(op->a, os);
      os << ' ' << opstr << ' ';
      p->PrintExpr(op->b, os);
      os << ')';
    }
  } else {
    p->PrintVecBinaryOp(opstr, op->dtype, op->a, op->b, os);
  }
}

void CodeGenTileLangTPU::VisitExpr_(const FloorModNode *op,
                                    std::ostream &os) { // NOLINT(*)
  PrintBinaryExpr(op, "%", os, this);
}

void CodeGenTileLangTPU::VisitExpr_(const FloorDivNode *op,
                                    std::ostream &os) { // NOLINT(*)
  PrintBinaryExpr(op, "/", os, this);
}

void CodeGenTileLangTPU::HandleVolatileLoads(const std::string &value,
                                             const BufferLoadNode *op,
                                             std::ostream &os) {
  os << value;
}

void CodeGenTileLangTPU::PrintVecElemLoadExpr(DataType t, int i,
                                              const std::string &value,
                                              std::ostream &os) {
  LOG(FATAL) << "Vector element expression at lane " << i << " with dtype " << t
             << " reached scalar-only TPU codegen";
}

void CodeGenTileLangTPU::AddFunction(const PrimFunc &f) {
  if (rv_shadow_) {
    // Do not accept hidden calls, loops or control flow in this finite outlet.
    size_t operations = 0, adds = 0;
    const bool scoped = rv_order_ || !rv_scope_entity_.empty();
    std::ostringstream route;
    std::set<int64_t> positions;
    std::set<const VarNode*> group_vars;
    size_t data_event = 0;
    std::set<const VarNode*> allocated, globals;
    std::set<const BufferNode*> declared, used;
    std::map<const BufferNode*, size_t> panel_values;
    std::set<size_t> panel_reads;
    for (auto kv : f->buffer_map) globals.insert(kv.second->data.get());
    // Only the canonical static, dominating Allocate/DeclBuffer prefix.
    bool in_sequence = false;
    std::function<void(const Stmt&)> visit = [&](const Stmt& s) {
      if (auto* n = s.as<SeqStmtNode>()) {
        RV_SHADOW_REQUIRE(!rv_shadow_mixed_ || !in_sequence);
        in_sequence = true;
        for (auto child : n->seq) visit(child);
      } else if (auto* n = s.as<AllocateNode>()) {
        if (rv_shadow_mixed_) {
          RV_SHADOW_REQUIRE(!in_sequence && allocated.size() < 16U);
          RV_SHADOW_REQUIRE(allocated.insert(n->buffer_var.get()).second);
          if (rv_panel_) CheckPanelPointer(n->buffer_var);
          RV_SHADOW_REQUIRE(n->dtype == DataType::Float(16) && n->extents.size() == 2U);
          RV_SHADOW_REQUIRE(is_one(n->condition));
          auto* d = n->body.as<DeclBufferNode>();
          RV_SHADOW_REQUIRE(d && d->buffer->data.same_as(n->buffer_var));
          RV_SHADOW_REQUIRE(d->buffer->shape.size() == 2U && d->buffer.scope() == "shared.dyn");
          for (int i = 0; i < 2; ++i) {
            auto* a = n->extents[i].as<IntImmNode>();
            auto* b = d->buffer->shape[i].as<IntImmNode>();
            RV_SHADOW_REQUIRE(a && b && a->value == b->value && a->value > 0);
          }
          if (scoped) {
            auto field = f->attrs.GetAttr<PrimExpr>(tl::tpuv7::AddressAttrKey(n->buffer_var->name_hint));
            RV_SHADOW_REQUIRE(field.defined());
            const auto* pos = field.value().as<IntImmNode>();
            RV_SHADOW_REQUIRE(pos && pos->value >= 0 && pos->value % 64 == 0);
            RV_SHADOW_REQUIRE(positions.insert(pos->value).second);
          }
          declared.insert(d->buffer.get());
          visit(d->body);
        } else {
          visit(n->body);
        }
      } else if (auto* n = s.as<DeclBufferNode>()) {
        RV_SHADOW_REQUIRE(!rv_shadow_mixed_);
        visit(n->body);
      }
      else {
        auto* evaluated = s.as<EvaluateNode>(); RV_SHADOW_REQUIRE(evaluated);
        auto* call = evaluated->value.as<CallNode>(); RV_SHADOW_REQUIRE(call);
        RV_SHADOW_REQUIRE(call->op.same_as(builtin::call_extern()) && !call->args.empty());
        auto* name = call->args[0].as<StringImmNode>();
        const bool add = name && name->value == rv_binary_;
        RV_SHADOW_REQUIRE(name && (name->value == "tl.tpu.copy" || (rv_shadow_mixed_ && add)));
        RV_SHADOW_REQUIRE_EQ(call->args.size(), add ? 4U : 3U);
        if (rv_shadow_mixed_) {
          RV_SHADOW_REQUIRE(in_sequence && call->dtype.is_handle());
          if (scoped) {
            RV_SHADOW_REQUIRE_LT(data_event, rv_shadow_events_.size());
            const auto& entry = rv_shadow_events_[data_event];
            RV_SHADOW_REQUIRE_EQ(std::string(entry.at("kind")), "configure");
            size_t n = ShadowIndex(entry.at("source_ordinal"), rv_shadow_calls_.size());
            RV_SHADOW_REQUIRE(rv_shadow_calls_[n].get() == call);
            data_event += 2;
          }
          int global_count = 0;
          int64_t tile[2] = {};
          for (size_t i = 1; i < call->args.size(); ++i) {
            auto* r = call->args[i].as<CallNode>();
            RV_SHADOW_REQUIRE(r && r->op.same_as(tl::RegionOp::Get()) && r->args.size() == 4U);
            auto* load = r->args[0].as<BufferLoadNode>();
            auto* mode = r->args[1].as<IntImmNode>();
            RV_SHADOW_REQUIRE(mode && mode->value == (add ? (i == 1 ? 2 : 1) : int(i)));
            RV_SHADOW_REQUIRE(load && load->indices.size() == 2U);
            auto b = load->buffer;
            RV_SHADOW_REQUIRE(b->dtype == DataType::Float(16) && b->shape.size() == 2U);
            RV_SHADOW_REQUIRE(b->strides.empty() && is_zero(b->elem_offset));
            const bool global = b.scope() == "global";
            if (rv_panel_) {
              // Reconstruct each producer from source ordinal and operand, including
              // the two destructive reuses. A reused slot must have been read.
              size_t id = ShadowIndex(rv_shadow_events_[data_event - 2].at("source_ordinal"), 16);
              size_t role = id % 4;
              RV_SHADOW_REQUIRE(add == (role == 2));
              RV_SHADOW_REQUIRE(global == (!add && (i == (role == 3 ? 2U : 1U))));
              if (global) {
                auto param = f->params[role == 3 ? 2 : role];
                auto col = load->indices[1].as<IntImmNode>();
                RV_SHADOW_REQUIRE(f->buffer_map.at(param).same_as(b));
                RV_SHADOW_REQUIRE(is_zero(load->indices[0]) && col && col->value == int64_t(id / 4 * 512));
              } else if (mode->value == 2) {
                auto it = panel_values.find(b.get());
                RV_SHADOW_REQUIRE(it == panel_values.end() || panel_reads.count(it->second));
                panel_values[b.get()] = id;
              } else {
                size_t producer = add ? id - (i == 2 ? 2 : 1) : id - 1;
                RV_SHADOW_REQUIRE(panel_values.count(b.get()) && panel_values.at(b.get()) == producer);
                RV_SHADOW_REQUIRE(panel_reads.insert(producer).second);
              }
            }
            if (global) {
              RV_SHADOW_REQUIRE(globals.count(b->data.get()));
              ++global_count;
            } else {
              RV_SHADOW_REQUIRE(declared.count(b.get()));
              used.insert(b.get());
              if (scoped) {
                RV_SHADOW_REQUIRE(group_vars.insert(b->data.get()).second);
                auto field = f->attrs.GetAttr<PrimExpr>(tl::tpuv7::AddressAttrKey(b->data->name_hint));
                RV_SHADOW_REQUIRE(field.defined());
                const auto* pos = field.value().as<IntImmNode>();
                RV_SHADOW_REQUIRE(pos && positions.count(pos->value));
                route << pos->value << ",";
              }
            }
            for (int j = 0; j < 2; ++j) {
              auto* size = b->shape[j].as<IntImmNode>();
              auto* offset = load->indices[j].as<IntImmNode>();
              auto* extent = r->args[j+2].as<IntImmNode>();
              RV_SHADOW_REQUIRE(size && offset && extent && extent->value > 0 && extent->value <= 4096);
              RV_SHADOW_REQUIRE(offset->value >= 0 && offset->value <= size->value - extent->value);
              RV_SHADOW_REQUIRE(global || extent->value == size->value);
              if (rv_static_serial_ || rv_subset_) {
                RV_SHADOW_REQUIRE_EQ(extent->value, rv_panel_ ? (j ? 512 : 64) : (j ? 32 : 4));
                RV_SHADOW_REQUIRE_EQ(offset->value % extent->value, 0);
              }
              if (i == 1) tile[j] = extent->value;
              RV_SHADOW_REQUIRE_EQ(tile[j], extent->value);
            }
          }
          RV_SHADOW_REQUIRE_EQ(global_count, add ? 0 : 1);
          RV_SHADOW_REQUIRE(rv_panel_ ? tile[0] * tile[1] == 32768 : tile[0] * tile[1] <= 4096);
          if (scoped) {
            RV_SHADOW_REQUIRE(rv_panel_ ? (tile[0] == 64 && tile[1] == 512) :
                                         (tile[0] == 4 && tile[1] == 32));
            route << ";";
            RV_SHADOW_REQUIRE_LT(data_event, rv_shadow_events_.size());
            if (rv_shadow_events_[data_event].at("kind") == "wait") {
              ++data_event;
              group_vars.clear();
            }
          }
        }
        ++operations;
        if (add) ++adds;
      }
    };
    visit(f->body);
    if (rv_subset_) {
      auto disjoint = f->GetAttr<Bool>("tir.noalias");
      auto cap = f->GetAttr<PrimExpr>("tilelang.tpu.lmem.problem.capacity");
      RV_SHADOW_REQUIRE(disjoint.defined() && disjoint.value()->value);
      RV_SHADOW_REQUIRE(globals.size() == 3 && positions.size() == declared.size());
      RV_SHADOW_REQUIRE(!positions.empty() && cap.defined());
      const auto* bytes = cap.value().as<IntImmNode>();
      RV_SHADOW_REQUIRE(bytes && bytes->value >= 64 && *positions.rbegin() <= bytes->value - 64);
      if (rv_panel_) {
        RV_SHADOW_REQUIRE(positions.size() == 4 && adds == 4 && panel_reads.size() == 12 &&
                          bytes->value == 262144);
        int64_t end = 0;
        for (int64_t pos : positions) {
          RV_SHADOW_REQUIRE(pos >= end && pos <= bytes->value - 1024);
          end = pos + 1024;
        }
      }
      RV_SHADOW_REQUIRE(operations == adds * 4 && adds >= 2);
    }
    if (rv_static_serial_) {
      RV_SHADOW_REQUIRE(positions.size() == 4 && declared.size() == 4 && adds == 2);
    }
    if (scoped) {
      RV_SHADOW_REQUIRE_EQ(data_event, rv_shadow_events_.size());
      RV_SHADOW_REQUIRE_EQ(route.str(), rv_scope_route_);
    }
    RV_SHADOW_REQUIRE_EQ(operations, rv_shadow_calls_.size());
    RV_SHADOW_REQUIRE(!rv_shadow_mixed_ || (adds && adds < operations && used == declared));
  }
  const bool tail_elided = rv_draft_ &&
      std::string(rv_draft_events_[2].at("rule")) == "rvt-model-loop-tail-elision-v1";
  if (rv_draft_ && (tail_elided || rv_draft_events_.size() != 6U)) {
    size_t extent = 1, loops = 0;
    tir::PostOrderVisit(f->body, [&](const ObjectRef& node) {
      if (const auto* op = node.as<tir::ForNode>()) {
        ICHECK_EQ(op->kind, tir::ForKind::kSerial);
        ICHECK(!op->thread_binding.defined() && op->annotations.empty());
        const auto* lo = op->min.as<IntImmNode>();
        const auto* n = op->extent.as<IntImmNode>();
        ICHECK(lo && n && lo->value == 0 && n->value >= 1 && n->value <= 8);
        extent = n->value; ++loops;
      }
    });
    ICHECK_LE(loops, 1U);
    ICHECK_EQ(extent * 6 + (tail_elided ? 0 : 1), rv_draft_events_.size());
  }
  if (rv_explain_) {
    rv_function_ = f->GetAttr<String>(tvm::attr::kGlobalSymbol).value();
    rv_task_index_ = 0;
    rv_task_id_.clear();
  }

  this->InitFuncState(f);
  buffer_shape.clear();
  buffer_stride.clear();
  buffer_addrs_.clear();
  descriptor_dtype_.clear();
  descriptor_element_count_.clear();
  descriptor_shape4_.clear();
  descriptor_rank_.clear();
  global_buffer_descriptor_.clear();
  compiler_descriptor_vars_.clear();
  // Finish() emits one shared preamble for the entire IRModule, so this is a
  // module-level OR rather than per-function state.  Resetting it here makes
  // an RVT function silently lose rvt_api.h when a later ordinary PrimFunc is
  // emitted in the same module.
  rvt_direct_call_count_ = 0;
  tpukernel_extern_count_ = 0;
  canonical_tpu_op_count_ = 0;
  tpukernel_parallel_depth_ = 0;
  TPUExternUsageExtractor extern_usage;
  extern_usage(f->body);
  ICHECK(!(extern_usage.has_portable_tpu_op && extern_usage.has_raw_rvt_op))
      << "Backend-neutral tl.tpu.* operations cannot share a kernel with raw "
         "rvt_* calls: compiler-owned and user-owned RV descriptors/lifecycle "
         "would conflict";
  ReserveKeywordsAsUnique();
  auto global_symbol = f->GetAttr<String>(tvm::attr::kGlobalSymbol);
  f_attrs = f->attrs;
  ICHECK(global_symbol.defined())
      << "CodeGenC: Expect PrimFunc to have the global_symbol attribute";
  auto buffer_map = f->buffer_map;
  this->PrintFuncPrefix(stream);
  CodeGenC::PrintType(f->ret_type, stream);
  this->PrintExtraAttrs(f, stream);
  std::string global_name = static_cast<std::string>(global_symbol.value());
  std::string entry = "main_kernel";
  if (!rv_comparison_entry_.empty()) {
    entry = rv_comparison_entry_;
    global_name = entry + "_inner";
  }
  ICHECK(global_name != "main" && global_name != "main_kernel")
      << "TPU inner-kernel global_symbol " << global_name
      << " conflicts with a generated runtime entry; use main_kernel_inner or "
         "another non-reserved name";
  this->stream << " " << global_name << "(";
  std::vector<std::string> params_name;
  std::vector<std::string> global_descriptor_declarations;

  // The stable wrapper ABI uses v1..vN for raw addresses and v(N+1)..v(2N)
  // for their descriptors.  Reserve those identifiers before allocating any
  // local/temporary name so a legal TIR Var named, for example, ``v2`` cannot
  // generate two C declarations with the same identifier.
  const int param_len = static_cast<int>(f->params.size());
  for (int index = 1; index <= 2 * param_len; ++index) {
    name_supply_->ReserveName("v" + std::to_string(index));
  }

  // Compute the contiguous global tensor stride from its normalized dim4.
  auto default_stride = [this](const std::string &node) {
    auto shape_it = buffer_shape.find(node);
    ICHECK(shape_it != buffer_shape.end() && shape_it->second.size() == 4U)
        << "Cannot compute a TPU tensor stride without a normalized dim4 for "
        << node;
    const auto &buf_shape = shape_it->second;
    auto [stride_it, inserted] =
        buffer_stride.emplace(node, std::vector<int>{1, 1, 1, 1});
    ICHECK(inserted) << "Duplicate TPU stride metadata for " << node;
    auto &stride = stride_it->second;
    for (int i = 2; i >= 0; i--) {
      int64_t next_stride =
          static_cast<int64_t>(buf_shape[i + 1]) * stride[i + 1];
      ICHECK_LE(next_stride, std::numeric_limits<int>::max())
          << "TileLang TPU global tensor stride exceeds the descriptor ABI "
             "int range";
      stride[i] = static_cast<int>(next_stride);
    }
  };

  // Generated ABI identifiers are positional and independent of name_hint.
  auto allocate_name = [&, this](const Var &v, int index, int length) {
    auto v_node = v.get();
    std::string vid = "v" + std::to_string(index + 1);
    std::string rid = "v" + std::to_string(index + 1 + length);

    auto buffer_node = buffer_map[v];
    ICHECK_EQ(buffer_node.scope(), "global")
        << "TileLang TPU kernel parameter " << buffer_node->name
        << " must use global scope";
    ICHECK(is_zero(buffer_node->elem_offset) && buffer_node->strides.empty() &&
           buffer_node->axis_separators.empty() &&
           buffer_node->buffer_type == BufferType::kDefault)
        << "TileLang TPU kernel parameter " << buffer_node->name
        << " must be a canonical zero-offset contiguous Buffer";
    auto shape = buffer_node->shape;
    auto dim4_shape = LowerGlobalShapeToDim4(shape);
    auto [shape_it, shape_inserted] = buffer_shape.emplace(rid, dim4_shape);
    ICHECK(shape_inserted) << "Duplicate TPU descriptor metadata for " << rid;
    default_stride(rid);
    std::string shape_s = Dim4Initializer(dim4_shape);

    int64_t tensor_size = tl::tpuv7::DescriptorElementCount(
        dim4_shape, "TileLang TPU global tensor");
    descriptor_dtype_[buffer_node->data.get()] = buffer_node->dtype;
    descriptor_element_count_[buffer_node->data.get()] = tensor_size;
    descriptor_shape4_[buffer_node->data.get()] = dim4_shape;
    descriptor_rank_[buffer_node->data.get()] = buffer_node->shape.size();
    std::string inst =
        "__tilelang_tpu_tensor_info " + rid + " = {.shape = " + shape_s +
        ", .stride = {0}, .addr = " + vid +
        (rv_panel_ ? " + (global_addr_t)panel_row * 2048 * 2" : "") +
        ", .default_stride = true};\n";
    global_descriptor_declarations.push_back(inst);
    this->var_idmap_[v_node] = rid;
    compiler_descriptor_vars_.insert(v_node);
    compiler_descriptor_vars_.insert(buffer_node->data.get());
    auto [descriptor_it, descriptor_inserted] =
        this->global_buffer_descriptor_.emplace(buffer_node->data.get(), rid);
    ICHECK(descriptor_inserted)
        << "Two TPU kernel parameters share one Buffer::data Var "
        << buffer_node->data->name_hint;
    return vid;
  };
  for (size_t i = 0; i < param_len; ++i) {
    tir::Var v = f->params[i];
    ICHECK(buffer_map.count(v))
        << "TileLang TPU source ABI supports only buffer parameters; scalar "
           "parameter "
        << v->name_hint << " has no host/device marshalling contract";
    std::string vid = allocate_name(v, i, param_len);
    params_name.push_back(vid);
    if (i != 0)
      stream << ", ";
    stream << restrict_keyword_ << ' ' << vid;
  }
  stream << ") {\n";

  this->PreFunctionBody(f);
  int func_scope = this->BeginScope();

  const bool use_compiler_owned_rv_lifecycle =
      target_programming_model_ == "rv" && extern_usage.has_portable_tpu_op;
  if (use_compiler_owned_rv_lifecycle) {
    this->PrintIndent();
    this->stream << "rvt_cfg_lanemask(gdma_get_lane_mask());\n";
    RecordRVEvent({{"kind", "lifecycle"}, {"position", "function_entry"},
                   {"operation", "rvt_cfg_lanemask"}, {"completion_contract", "UNKNOWN"}});
  }

  // One device loop over contiguous 64-row panels. The finite inner plan
  // ends with a checked drain before any slot is reused by the next panel.
  if (rv_panel_) {
    stream << "  for (int panel_row = 0; panel_row < 2048; panel_row += 64) {\n";
  }
  for (const std::string &declaration : global_descriptor_declarations) {
    this->PrintIndent();
    this->stream << declaration;
  }
  this->PrintStmt(f->body);
  if (rv_panel_) stream << "  }\n";
  ICHECK_EQ(tpukernel_parallel_depth_, 0)
      << "TPU-Kernel parallel_start has no matching end";
  this->EndScope(func_scope);
  this->PrintIndent();
  this->stream << "}\n\n";

  if (rv_shadow_) {
    RV_SHADOW_REQUIRE_EQ(rv_shadow_cursor_, rv_shadow_events_.size());
    RV_SHADOW_REQUIRE_EQ(pending_load_.tr, 0);
    RV_SHADOW_REQUIRE_EQ(rv_scope_cursor_, rv_scope_boundaries_.size());
    RV_SHADOW_REQUIRE_EQ(static_cast<size_t>(rv_task_index_), rv_shadow_calls_.size());
  }
  // Stable runtime wrapper shared by both device programming models.
  this->stream << "typedef struct {\n";
  for (auto &name : params_name) {
    this->stream << "  " << restrict_keyword_ << " " << name << ";\n";
  }
  std::string api_name = "tpu_kernel_api_main_inner_args_t";
  this->stream << "} " << api_name << ";\n";
  // The selected backend uniquely owns its command-stream lifecycle.
  this->stream << "int "
               << entry << "(const void * args) {\n"
               << "  " << api_name << " *api = (" << api_name << "*)args;\n";
  if (target_programming_model_ == "tpukernel") {
    this->stream << "  tpu_initialize();\n";
  } else if (use_compiler_owned_rv_lifecycle) {
    this->stream << "  rvt_kernel_start();\n";
    RecordRVEvent({{"kind", "lifecycle"}, {"position", "before_function"},
                   {"operation", "rvt_kernel_start"}, {"completion_contract", "UNKNOWN"}});
  }
  this->stream << "  " << global_name << "(";
  int name_index = 0;
  int name_len = params_name.size();
  for (auto &name : params_name) {
    if (name_index != 0)
      this->stream << "    ";
    this->stream << "api->" << name;

    if (name_index == name_len - 1)
      this->stream << ");";
    else
      this->stream << ",";
    this->stream << "\n";
    name_index += 1;
  }
  if (params_name.empty()) {
    this->stream << ");\n";
  }
  if (target_programming_model_ == "tpukernel") {
    this->stream << "  tpu_poll();\n";
  } else if (rv_draft_) {
    ICHECK_EQ(rv_task_index_, 2);
    if (!tail_elided) EmitRVDraftWait(rv_draft_events_.size() - 1);
  } else if (use_compiler_owned_rv_lifecycle) {
    this->stream << "  rvt_sync_i(0xdeadbeef, 0);\n";
    RecordRVEvent({{"kind", "lifecycle"}, {"position", "after_function"},
                   {"operation", "rvt_sync_i"}, {"completion_contract", "UNKNOWN"}});
  }
  this->stream << "  return 0;\n}\n";
  this->stream << "TPUKERNEL_FUNC_REGISTER("
               << entry << ")\n";
}

} // namespace codegen
} // namespace tvm
