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

#include "codegen_tpu.h"
#include "tpu_target_info.h"
#include "tpuv7_lmem.h"
#include <algorithm>
#include <stdexcept>
#include <tvm/node/serialization.h>

namespace tvm {
namespace codegen {

// Return source code for the complete chip/programming-model Target identity.
// Host runtime and PPL SDK selection remain outside this codegen boundary.
Map<String, ObjectRef> BuildTileLangTPUObserved(IRModule mod, Target target, bool explain,
    Optional<Array<Map<String, String>>> draft = NullOpt,
    Optional<Array<Map<String, String>>> shadow = NullOpt,
    Array<PrimExpr> source_calls = {}, bool model_wait = false, bool mixed = false,
    bool synthetic_tr = false, Optional<Map<String, String>> scope = NullOpt,
    Array<Map<String, String>> actions = {}, bool reference = false,
    Optional<Map<String, String>> order = NullOpt, bool serial_layout = false,
    bool subset = false) {
  bool output_ssa = false;
  tl::tpu::TargetSelection selection =
      tl::tpu::ResolveTarget(target, "TileLang TPU codegen");
  CodeGenTileLangTPU cg(selection.chip, selection.programming_model);
  cg.Init(output_ssa);
  if (explain) {
    ICHECK_EQ(selection.programming_model, "rv");
    cg.EnableRVExplain();
  }
  if (draft.defined()) cg.EnableRVDraft(draft.value());
  if (shadow.defined()) cg.EnableRVShadow(shadow.value(), source_calls, model_wait, mixed,
                                           synthetic_tr, serial_layout);
  if (scope.defined()) cg.EnableRVScopes(scope.value(), actions);
  if (order.defined()) cg.EnableRVOrder(order.value(), actions, subset);

  ICHECK_EQ(mod->functions.size(), 1U)
      << "TileLang TPU runtime codegen currently accepts exactly one PrimFunc "
         "per module because it emits one registered main_kernel entry; inline "
         "or split helper PrimFuncs before this boundary";

  for (auto kv : mod->functions) {
    ICHECK(kv.second->IsInstance<PrimFuncNode>())
        << "TileLang TPU codegen can only take PrimFunc";
    auto f = Downcast<PrimFunc>(kv.second);
    Optional<Target> function_target = f->GetAttr<Target>(tvm::attr::kTarget);
    if (function_target.defined()) {
      tl::tpu::TargetSelection function_selection = tl::tpu::ResolveTarget(
          function_target.value(), "TileLang TPU codegen PrimFunc");
      tl::tpu::CheckSameSelection(function_selection, selection,
                                  "TileLang TPU codegen");
    }
    if (reference) cg.EnableRVReference(f);
    cg.AddFunction(f);
  }

  String source = cg.Finish();
  if (reference)
    source = String("#error TILELANG_RV_SERIAL_REFERENCE_DO_NOT_COMPILE\n") + source;
  if (draft.defined()) {
    // Unconditional, first directive: even defining the placeholder parameters
    // cannot turn this artifact into a compilable kernel.
    if (std::string(draft.value()[2].at("rule")) != "rvt-global-unbound-v1") {
      source = String("#ifndef TILELANG_RV_EXPLICIT_PRIVATE_BUILD\n"
                      "#error TILELANG_RV_BOUND_TEXT_REQUIRES_PRIVATE_BUILD_ADMISSION\n"
                      "#endif\n") + source;
    } else {
      source = String("#error TILELANG_RV_UNADMITTED_CANDIDATE_DO_NOT_COMPILE\n") + source;
    }
  }
  if (shadow.defined())
    source = String(mixed
        ? "#error TILELANG_RV_MIXED_SHADOW_UNBOUND_DO_NOT_COMPILE\n"
        : model_wait
        ? "#error TILELANG_RV_CONDITIONAL_MODEL_WAIT_DO_NOT_COMPILE\n"
        : "#error TILELANG_RV_SHADOW_SCHEDULE_UNBOUND_DO_NOT_COMPILE\n") + source;
  return {{"source", source}, {"events", cg.RVEvents()}};
}

std::string BuildTileLangTPU(IRModule mod, Target target) {
  return Downcast<String>(BuildTileLangTPUObserved(mod, target, false).at("source"));
}

// No permit, build or launch counterpart. Always emits an unconditional #error.
// Only describe guarded text. No corresponding build or launch registration.
TVM_REGISTER_GLOBAL("target.describe.tilelang_rv_serial_reference_v1")
    .set_body_typed([](IRModule mod, Target target, String image) {
      if (mod->functions.size() != 1U || !(*mod->functions.begin()).second.as<PrimFuncNode>() ||
          SaveJSON(mod) != std::string(image))
        throw std::invalid_argument("invalid serial reference module");
      return BuildTileLangTPUObserved(mod, target, true, NullOpt, NullOpt, {},
                                     false, false, false, NullOpt, {}, true);
    });

TVM_REGISTER_GLOBAL("target.describe.tilelang_rv_order_v1")
    .set_body_typed([](IRModule mod, Target target, String image,
                       Array<Map<String, String>> original, Array<PrimExpr> calls,
                       Map<String, String> header, Array<Map<String, String>> instructions) {
      if (!header.count("version") || header.at("version") != "rv-order-v1" ||
          mod->functions.size() != 1U || !(*mod->functions.begin()).second.as<PrimFuncNode>() ||
          SaveJSON(mod) != std::string(image))
        throw std::invalid_argument("invalid RV shadow input: assigned module");
      return BuildTileLangTPUObserved(mod, target, true, NullOpt, original, calls,
                                     false, true, true, NullOpt, instructions, false, header);
    });

// Consume only subsets of existing load/Add boundaries. The normal mixed
// shadow guard is unconditional, including when all pairs are split.
TVM_REGISTER_GLOBAL("target.describe.tilelang_rv_pair_subset_v1")
    .set_body_typed([](IRModule mod, Target target, String image,
                       Array<Map<String, String>> original, Array<PrimExpr> calls,
                       Map<String, String> header, Array<Map<String, String>> instructions) {
      if (mod->functions.size() != 1U || SaveJSON(mod) != std::string(image))
        throw std::invalid_argument("invalid RV subset assignment");
      auto* f = (*mod->functions.begin()).second.as<PrimFuncNode>();
      if (!f || f->params.size() != 3 || f->buffer_map.size() != 3 ||
          !f->GetAttr<Target>(tvm::attr::kTarget).defined())
        throw std::invalid_argument("invalid RV subset function");
      return BuildTileLangTPUObserved(mod, target, true, NullOpt, original, calls,
                                     false, true, true, NullOpt, instructions, false,
                                     header, false, true);
    });

// Separate test-only sink. The reference and subset description guards above
// are unchanged. Never route a compiler default or an ordinary build here.
static Map<String, ObjectRef> DescribeRVBinary(
    bool panel, IRModule mod, Target target, String image, String purpose,
    String variant, String operation, String domain, Array<Map<String, String>> events,
    Array<PrimExpr> calls, Map<String, String> header, Array<Map<String, String>> rows) {
  const char* version = panel ? "rv-binary-comparison-v2" : "rv-binary-comparison-v1";
  if (purpose != version || mod->functions.size() != 1 ||
      (domain != "model" && domain != "board") || (variant != "S" && variant != "G") ||
      SaveJSON(mod) != std::string(image))
    throw std::invalid_argument("invalid comparison request");
  const auto selection = tl::tpu::ResolveTarget(target, "RV comparison");
  auto f = Downcast<PrimFunc>((*mod->functions.begin()).second);
  auto attr = f->GetAttr<Target>(tvm::attr::kTarget);
  if (!attr.defined()) throw std::invalid_argument("missing comparison target");
  tl::tpu::CheckSameSelection(tl::tpu::ResolveTarget(attr.value(), "function"),
                              selection, "RV comparison");
  CodeGenTileLangTPU cg(selection.chip, selection.programming_model);
  cg.Init(false);
  cg.EnableRVExplain();
  cg.EnableRVComparison(f, operation, variant == "G", panel);
  if (variant == "G") {
    if (calls.size() != (panel ? 16U : 20U) || !header.count("mask") ||
        header.at("mask") != (panel ? "111" : "1111") || rows.size() != calls.size())
      throw std::invalid_argument("expected verified cross-tile groups");
    cg.EnableRVShadow(events, calls, false, true, true);
    cg.EnableRVOrder(header, rows, true);
  } else {
    if (!events.empty() || !calls.empty() || !header.empty() || !rows.empty())
      throw std::invalid_argument("unexpected serial sidecar");
    cg.EnableRVReference(f);
  }
  cg.AddFunction(f);
  std::string guard =
      "#if !defined(TILELANG_RV_BINARY_TEST) || !defined(TILELANG_TPU_RV) || "
      "!defined(__tpub_7_1_e__) || !defined(__bm1690e__) || !defined(__sg2260e__) || "
      "defined(TILELANG_RV_OBJECT_ONLY) || defined(TILELANG_TPU_TPUKERNEL) || "
      "defined(TILELANG_RV_PCIE_PAIR_V1) || defined(TILELANG_RV_LATE_MODEL_TEST) || ";
  if (panel) guard += "!defined(TILELANG_RV_PANEL_TEST) || ";
  guard += domain == "board"
               ? "!defined(libkernel_EXPORTS) || !defined(__riscv) || __riscv_xlen != 64 || "
                 "defined(USING_CMODEL) || defined(kernel_EXPORTS)"
               : "!defined(kernel_EXPORTS) || !defined(USING_CMODEL) || !defined(__x86_64__) || "
                 "defined(USING_PCIE) || defined(libkernel_EXPORTS)";
  guard += "\n#error TILELANG_RV_BINARY_TEST_ONLY\n#endif\n"
           "static const char purpose[] __attribute__((used, section(\".tilelang.rv.binary\")))"
           " = \"" + std::string(purpose) + ":" + std::string(domain) + ":" +
           std::string(variant) + ":" + std::string(operation) + "\";\n";
  return Map<String, ObjectRef>{{"source", String(guard) + cg.Finish()},
                                {"events", cg.RVEvents()}};
}

TVM_REGISTER_GLOBAL("target.describe.tilelang_rv_binary_comparison_v1")
    .set_body_typed([](IRModule mod, Target target, String image, String purpose,
                       String variant, String operation, String domain,
                       Array<Map<String, String>> events, Array<PrimExpr> calls,
                       Map<String, String> header, Array<Map<String, String>> rows) {
      return DescribeRVBinary(false, mod, target, image, purpose, variant, operation, domain,
                              events, calls, header, rows);
    });

TVM_REGISTER_GLOBAL("target.describe.tilelang_rv_binary_comparison_v2")
    .set_body_typed([](IRModule mod, Target target, String image, String purpose,
                       String variant, String operation, String domain,
                       Array<Map<String, String>> events, Array<PrimExpr> calls,
                       Map<String, String> header, Array<Map<String, String>> rows) {
      return DescribeRVBinary(true, mod, target, image, purpose, variant, operation, domain,
                              events, calls, header, rows);
    });

// Called *after* the shadow and serial visitors validate the complete TIR,
// spans, region types, distinct slots, call identities and wait prefixes.
// In source order, recover the producer of each Add input and store. The
// shared drain must join the next left load to the previous Add.
static void CheckRVLoadAddPair(const PrimFunc& f, const Array<PrimExpr>& calls,
                               const Array<Map<String, String>>& rows, bool serial) {
  auto require = [](bool ok) {
    if (!ok) throw std::invalid_argument("invalid RV load/Add data flow");
  };
  auto region = [](const PrimExpr& op, size_t arg) {
    return op.as<tir::CallNode>()->args[arg].as<tir::CallNode>()->args[0].as<tir::BufferLoadNode>();
  };
  auto global = [&](const tir::BufferLoadNode* use, size_t param, int64_t column) {
    require(use->buffer->data.same_as(f->buffer_map.at(f->params[param])->data) &&
            use->indices[1].as<IntImmNode>()->value == column);
  };
  auto number = [&](const std::string& key) {
    auto field = f->GetAttr<PrimExpr>(key);
    require(field.defined());
    auto* value = field.value().as<IntImmNode>();
    require(value && value->dtype == DataType::Int(64));
    return value->value;
  };
  // A matching serialization does not certify a changed allocation problem.
  using namespace tl::tpuv7;
  const std::string problem = "tilelang.tpu.lmem.problem.";
  const auto capacity = number(problem + "capacity");
  require(capacity == kBankNum * kBankSize && number(problem + "bank_count") == kBankNum &&
          number(problem + "bank_size") == kBankSize &&
          number(problem + "alignment") == kTensorAlignBytes &&
          number(problem + "buffer_count") == 4);
  auto slot = [&](size_t task, size_t arg) {
    auto key = AddressAttrKey(region(calls[task], arg)->buffer->data->name_hint);
    auto address = number(key);
    require(address >= 0 && address <= capacity - kTensorAlignBytes);
    return address;
  };
  size_t next = 0, prior_add = 0;
  int64_t right_slot = -1, result_slot = -1;
  std::vector<size_t> expected;
  for (int tile = 0; tile < 2; ++tile) {
    const size_t left = next++, right = next++, add = next++, store = next++;
    for (auto i : {left, right, add, store})
      require(calls[i].as<tir::CallNode>()->args.size() == (i == add ? 4U : 3U));
    global(region(calls[left], 1), 0, tile * 32);
    global(region(calls[right], 1), 1, tile * 32);
    global(region(calls[store], 2), 2, tile * 32);
    auto same = [&](size_t producer, size_t dest, size_t reader, size_t input) {
      require(region(calls[producer], dest)->buffer.same_as(region(calls[reader], input)->buffer));
    };
    same(left, 2, add, 2);
    same(right, 2, add, 3);
    same(add, 1, store, 1);
    // All four roles overlap at the shared drain (checked by AddFunction).
    // Only the right input and the result reuse their slots after it.
    slot(left, 2);
    if (tile == 0) {
      right_slot = slot(right, 2);
      result_slot = slot(add, 1);
      expected.push_back(left);
    } else {
      require(slot(right, 2) == right_slot && slot(add, 1) == result_slot);
      auto pos = std::find(expected.begin(), expected.end(), prior_add);
      require(pos != expected.end());
      size_t rank = pos - expected.begin();
      require(rows[rank].at("step") == (serial ? "rename" : "late") && rows[rank].at("tr") == "11" &&
              rows[rank + 1].at("step") == (serial ? "single" : "join"));
      expected.insert(pos, left);
    }
    expected.insert(expected.end(), {right, add, store});
    prior_add = add;
  }
  for (size_t i = 0; i < expected.size(); ++i)
    require(rows[i].at("source") == std::to_string(expected[i]));
}

// Bind the purpose at registration. These functions only return text and events.
template <bool ModelTest, bool FirstPair = false, bool Direction = false,
          bool LateModel = false, bool PciePair = false>
static Map<String, ObjectRef> DescribeSerialUnit(
    IRModule mod, Target target, String image, Array<Map<String, String>> events,
    Array<PrimExpr> calls, Map<String, String> header,
    Array<Map<String, String>> instructions) {
  if (mod->functions.size() != 1U || !(*mod->functions.begin()).second.as<PrimFuncNode>() ||
      SaveJSON(mod) != std::string(image))
    throw std::invalid_argument("invalid RV static serial module");
  auto f = Downcast<PrimFunc>((*mod->functions.begin()).second);
  auto selection = tl::tpu::ResolveTarget(target, "RV serial object");
  auto bound = f->GetAttr<Target>(tvm::attr::kTarget);
  if (!bound.defined()) throw std::invalid_argument("missing RV target");
  tl::tpu::CheckSameSelection(tl::tpu::ResolveTarget(bound.value(), "RV serial function"),
                              selection, "RV serial object");
  CodeGenTileLangTPU cg(selection.chip, selection.programming_model);
  cg.Init(false);
  cg.EnableRVExplain();
  if constexpr (LateModel) {
    static_assert(FirstPair && ModelTest && !Direction);
    if (!header.count("version") || header.at("version") != "rv-late-model-test-v1" ||
        !header.count("variant") || header.at("variant") != "G_late")
      throw std::invalid_argument("invalid RV late model purpose");
    header.Set("version", "rv-order-v1");
  }
  if constexpr (PciePair) {
    static_assert(FirstPair && !ModelTest && !Direction && !LateModel);
    if (selection.chip != "bm1690e" || selection.programming_model != "rv" ||
        header.size() != 5 || !header.count("version") || !header.count("variant") ||
        !header.count("purpose") || header.at("purpose") != "PCIE_RV_OFFLINE_ONLY" ||
        header.at("version") != "rv-pcie-pair-v1" ||
        (header.at("variant") != "S_desc" && header.at("variant") != "G_late"))
      throw std::invalid_argument("invalid RV PCIe pair request");
    const bool serial = header.at("variant") == "S_desc";
    // The regular visitor also checks the declaration and each use. Verify the
    // pointer element itself before the visitor interprets it as local storage.
    auto check_pointer = [](const tir::Var& var, const char* scope) {
      auto* p = var->type_annotation.as<PointerTypeNode>();
      auto* t = p ? p->element_type.as<PrimTypeNode>() : nullptr;
      if (!t || t->dtype != DataType::Float(16) || p->storage_scope != scope)
        throw std::invalid_argument("invalid RV PCIe buffer pointer");
    };
    for (auto entry : f->buffer_map) check_pointer(entry.second->data, "global");
    auto stmt = f->body;
    size_t count = 0;
    while (auto* a = stmt.as<tir::AllocateNode>()) {
      check_pointer(a->buffer_var, "shared.dyn");
      auto* d = a->body.as<tir::DeclBufferNode>();
      if (!d || !d->buffer->data.same_as(a->buffer_var) || ++count > 4)
        throw std::invalid_argument("invalid RV PCIe declaration");
      stmt = d->body;
    }
    if (count != 4) throw std::invalid_argument("invalid RV PCIe allocation count");
    header.erase("purpose");
    header.Set("version", serial ? "rv-order-v2" : "rv-order-v1");
  }
  cg.EnableRVStaticSerial(f, events, calls, header, instructions, FirstPair, Direction);
  cg.AddFunction(f);
  if constexpr (PciePair) {
    const bool serial = header.at("variant") == "S_desc";
    CheckRVLoadAddPair(f, calls, instructions, serial);
    const std::string guard =
        "#if !defined(TILELANG_RV_PCIE_PAIR_V1) || !defined(libkernel_EXPORTS) || "
        "!defined(TILELANG_TPU_RV) || !defined(__tpub_7_1_e__) || !defined(__bm1690e__) || "
        "!defined(__sg2260e__) || !defined(__riscv) || __riscv_xlen != 64 || "
        "defined(USING_CMODEL) || defined(kernel_EXPORTS) || defined(TILELANG_TPU_TPUKERNEL) || "
        "defined(TILELANG_RV_LATE_MODEL_TEST) || defined(TILELANG_RV_DESCRIPTOR_TEST) || "
        "defined(TILELANG_RV_OBJECT_ONLY)\n#error TILELANG_RV_PCIE_OFFLINE_ONLY\n#endif\n"
        "static const char rv_pair_purpose[] __attribute__((used, section(\".tilelang.rv.pcie\")))"
        " = \"rv-pcie-pair-v1:";
    auto purpose = guard + (serial ? "S_desc" : "G_late") + "\";\n";
    return {{"source", String(purpose) + cg.Finish()}, {"events", cg.RVEvents()}};
  }
  if (FirstPair) {
    std::string guard =
        "#if !defined(USING_CMODEL) || !defined(__tpub_7_1_e__) || "
        "!defined(__bm1690e__) || !defined(__sg2260e__) || "
        "!defined(TILELANG_TPU_RV) || !defined(kernel_EXPORTS) || defined(USING_PCIE)\n"
        "#error TILELANG_RV_FIRST_PAIR_TEST_ONLY\n#endif\n";
    if constexpr (LateModel) {
      CheckRVLoadAddPair(f, calls, instructions, false);
      // A data-only purpose stamp distinguishes this unit even when the
      // instruction bytes coincide with a relocatable-only control.
      guard +=
          "#if !defined(TILELANG_RV_LATE_MODEL_TEST) || defined(TILELANG_RV_OBJECT_ONLY) || "
          "defined(TILELANG_RV_DESCRIPTOR_TEST)\n"
          "#error TILELANG_RV_LATE_MODEL_TEST_ONLY\n#endif\n"
          "static const char rv_test_purpose[] __attribute__((used, section(\".tilelang.rv.test\")))"
          " = \"rv-late-model-test-v1\";\n";
      return {{"source", String(guard) + cg.Finish()}, {"events", cg.RVEvents()}};
    }
    guard += header.at("variant") == "S_desc"
        ? "#if !defined(TILELANG_RV_DESCRIPTOR_TEST) || defined(TILELANG_RV_OBJECT_ONLY)\n"
          "#error TILELANG_RV_DESCRIPTOR_TEST_ONLY\n#endif\n"
        : "#if !defined(TILELANG_RV_OBJECT_ONLY) || defined(TILELANG_RV_DESCRIPTOR_TEST)\n"
          "#error TILELANG_RV_RELOCATABLE_ONLY\n#endif\n";
    return {{"source", String(guard) + cg.Finish()}, {"events", cg.RVEvents()}};
  }
  const char* guard = ModelTest
      ? "#if !defined(USING_CMODEL) || !defined(__tpub_7_1_e__) || "
        "!defined(__bm1690e__) || !defined(__sg2260e__) || "
        "!defined(TILELANG_TPU_RV) || !defined(kernel_EXPORTS) || "
        "defined(USING_PCIE)\n#error TILELANG_RV_SERIAL_MODEL_TEST_ONLY\n#endif\n"
      : "#if !defined(USING_CMODEL) || !defined(__tpub_7_1_e__) || "
        "!defined(__bm1690e__) || !defined(__sg2260e__) || "
        "!defined(TILELANG_TPU_RV) || !defined(kernel_EXPORTS) || "
        "defined(USING_PCIE)\n#error TILELANG_RV_STATIC_MODEL_ONLY\n#endif\n";
  return {{"source", String(guard) + cg.Finish()}, {"events", cg.RVEvents()}};
}

TVM_REGISTER_GLOBAL("target.describe.tilelang_rv_pcie_pair_v1")
    .set_body_typed(DescribeSerialUnit<false, true, false, false, true>);

TVM_REGISTER_GLOBAL("target.describe.tilelang_rv_serial_et_rel_v1")
    .set_body_typed(DescribeSerialUnit<false>);

TVM_REGISTER_GLOBAL("target.describe.tilelang_rv_serial_model_test_v1")
    .set_body_typed(DescribeSerialUnit<true>);

TVM_REGISTER_GLOBAL("target.describe.tilelang_rv_first_pair_test_v1")
    .set_body_typed(DescribeSerialUnit<true, true>);

TVM_REGISTER_GLOBAL("target.describe.tilelang_rv_late_model_test_v1")
    .set_body_typed(DescribeSerialUnit<true, true, false, true>);

// Separate object-only endpoint. No runtime registration or link step.
TVM_REGISTER_GLOBAL("target.describe.tilelang_rv_pair_direction_v1")
    .set_body_typed(DescribeSerialUnit<true, true, true>);

// Source order on a separately replayed assignment. No launch counterpart.
TVM_REGISTER_GLOBAL("target.describe.tilelang_rv_serial_layout_v1")
    .set_body_typed([](IRModule mod, Target target, String image,
                       Array<Map<String, String>> original, Array<PrimExpr> calls,
                       Map<String, String> header, Array<Map<String, String>> instructions) {
      if (!header.count("version") || header.at("version") != "rv-serial-layout-v1" ||
          !header.count("variant") || header.at("variant") != "S_layout" ||
          mod->functions.size() != 1U || !(*mod->functions.begin()).second.as<PrimFuncNode>() ||
          SaveJSON(mod) != std::string(image))
        throw std::invalid_argument("invalid RV serial layout input");
      return BuildTileLangTPUObserved(mod, target, true, NullOpt, original, calls,
                                     false, true, true, NullOpt, instructions, false, header, true);
    });

// Keep the first independent prefetch's synthetic TR with one wait per task.
TVM_REGISTER_GLOBAL("target.describe.tilelang_rv_serial_descriptor_v1")
    .set_body_typed([](IRModule mod, Target target, String image,
                       Array<Map<String, String>> original, Array<PrimExpr> calls,
                       Map<String, String> header, Array<Map<String, String>> instructions) {
      if (!header.count("version") || header.at("version") != "rv-order-v2" ||
          !header.count("variant") || header.at("variant") != "S_desc" ||
          mod->functions.size() != 1U || !(*mod->functions.begin()).second.as<PrimFuncNode>() ||
          SaveJSON(mod) != std::string(image))
        throw std::invalid_argument("invalid RV serial descriptor request");
      return BuildTileLangTPUObserved(mod, target, true, NullOpt, original, calls,
                                     false, true, true, NullOpt, instructions, false, header);
    });

TVM_REGISTER_GLOBAL("target.describe.tilelang_rv_shadow_schedule")
    .set_body_typed([](IRModule mod, Target target, Array<Map<String, String>> events,
                      Array<PrimExpr> source_calls) {
      return BuildTileLangTPUObserved(mod, target, true, NullOpt, events, source_calls);
    });

// Analysis only. No model wait interpretation, compilation or launch permit.
TVM_REGISTER_GLOBAL("target.describe.tilelang_rv_mixed_shadow_v1")
    .set_body_typed([](IRModule mod, Target target, Array<Map<String, String>> events,
                      Array<PrimExpr> source_calls) {
      if (mod->functions.size() != 1U || !(*mod->functions.begin()).second.as<PrimFuncNode>())
        throw std::invalid_argument("mixed Shadow requires one PrimFunc");
      return BuildTileLangTPUObserved(mod, target, true, NullOpt, events, source_calls,
                                     false, true);
    });

// Synthetic descriptor pool. The guard and abstract waits are unconditional.
TVM_REGISTER_GLOBAL("target.describe.tilelang_rv_mixed_shadow_v2")
    .set_body_typed([](IRModule mod, Target target, Array<Map<String, String>> events,
                       Array<PrimExpr> source_calls) {
      if (mod->functions.size() != 1U || !(*mod->functions.begin()).second.as<PrimFuncNode>())
        throw std::invalid_argument("descriptor Shadow requires one PrimFunc");
      return BuildTileLangTPUObserved(mod, target, true, NullOpt, events, source_calls,
                                     false, true, true);
    });

// Separate description only. No control implementation or executable output.
TVM_REGISTER_GLOBAL("target.describe.tilelang_rv_mixed_shadow_v3")
    .set_body_typed([](IRModule mod, Target target, Array<Map<String, String>> events,
                       Array<PrimExpr> source_calls, Map<String, String> scope,
                       Array<Map<String, String>> actions) {
      if (mod->functions.size() != 1U || !(*mod->functions.begin()).second.as<PrimFuncNode>())
        throw std::invalid_argument("scope Shadow requires one PrimFunc");
      return BuildTileLangTPUObserved(mod, target, true, NullOpt, events, source_calls,
                                     false, true, true, scope, actions);
    });

// No build/launch/permit counterpart. The same finite native node/event checks
// apply. Conditions are reported by the reviewed offline rule, never by flags.
TVM_REGISTER_GLOBAL("target.describe.tilelang_rv_conditional_model_wait")
    .set_body_typed([](IRModule mod, Target target, Array<Map<String, String>> events,
                      Array<PrimExpr> source_calls, String rule) {
      if (std::string(rule) != "rv-model-prefix-wait-v1")
        throw std::invalid_argument("unreviewed conditional model wait rule");
      return BuildTileLangTPUObserved(mod, target, true, NullOpt, events, source_calls, true);
    });

TVM_REGISTER_GLOBAL("target.build.tilelang_tpu_explain")
    .set_body_typed([](IRModule mod, Target target) {
      return BuildTileLangTPUObserved(mod, target, true);
    });

TVM_REGISTER_GLOBAL("target.build.tilelang_tpu")
    .set_body_typed(BuildTileLangTPU);

TVM_REGISTER_GLOBAL("target.describe.tilelang_rv_lowering_draft")
    .set_body_typed([](IRModule mod, Target target, Array<Map<String, String>> events) {
      ICHECK_EQ(events.size(), 6U);
      ICHECK_EQ(std::string(events[2].at("rule")), "rvt-global-unbound-v1");
      ICHECK_EQ(std::string(events[5].at("rule")), "rvt-global-unbound-v1");
      return BuildTileLangTPUObserved(mod, target, true, events);
    });

// Explicit text export only. Not reachable through normal kernel_source.
TVM_REGISTER_GLOBAL("target.describe.tilelang_rv_model_bound_text")
    .set_body_typed([](IRModule mod, Target target, Array<Map<String, String>> events) {
      ICHECK_EQ(events.size(), 6U);
      ICHECK_EQ(std::string(events[2].at("rule")), "rvt-model-serial-copy-v1");
      ICHECK_EQ(std::string(events[5].at("rule")), "rvt-model-serial-copy-v1");
      return BuildTileLangTPUObserved(mod, target, true, events);
    });

// Finite serial loop text: a separate rule; old single-tile APIs stay strict.
TVM_REGISTER_GLOBAL("target.describe.tilelang_rv_model_loop_text")
    .set_body_typed([](IRModule mod, Target target, Array<Map<String, String>> events) {
      ICHECK_GE(events.size(), 7U);
      ICHECK_LE(events.size(), 49U);
      ICHECK_EQ(events.size() % 6, 1U);
      ICHECK_EQ(std::string(events[2].at("rule")), "rvt-model-loop-copy-v1");
      return BuildTileLangTPUObserved(mod, target, true, events);
    });

TVM_REGISTER_GLOBAL("target.describe.tilelang_rv_model_wait_elided_text")
    .set_body_typed([](IRModule mod, Target target, Array<Map<String, String>> events) {
      ICHECK_GE(events.size(), 6U);
      ICHECK_LE(events.size(), 48U);
      ICHECK_EQ(events.size() % 6, 0U);
      ICHECK_EQ(std::string(events[2].at("rule")), "rvt-model-loop-tail-elision-v1");
      return BuildTileLangTPUObserved(mod, target, true, events);
    });

} // namespace codegen
} // namespace tvm
