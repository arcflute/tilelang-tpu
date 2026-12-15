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

// Both describe-only leaves require live, checked serial TIR. Neither can load a module.
// Bind the purpose at registration, never from a caller-supplied permission bit.
template <bool ModelTest, bool FirstPair = false>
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
  cg.EnableRVStaticSerial(f, events, calls, header, instructions, FirstPair);
  cg.AddFunction(f);
  if (FirstPair) {
    std::string guard =
        "#if !defined(USING_CMODEL) || !defined(__tpub_7_1_e__) || "
        "!defined(__bm1690e__) || !defined(__sg2260e__) || "
        "!defined(TILELANG_TPU_RV) || !defined(kernel_EXPORTS) || defined(USING_PCIE)\n"
        "#error TILELANG_RV_FIRST_PAIR_TEST_ONLY\n#endif\n";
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

TVM_REGISTER_GLOBAL("target.describe.tilelang_rv_serial_et_rel_v1")
    .set_body_typed(DescribeSerialUnit<false>);

TVM_REGISTER_GLOBAL("target.describe.tilelang_rv_serial_model_test_v1")
    .set_body_typed(DescribeSerialUnit<true>);

TVM_REGISTER_GLOBAL("target.describe.tilelang_rv_first_pair_test_v1")
    .set_body_typed(DescribeSerialUnit<true, true>);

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
