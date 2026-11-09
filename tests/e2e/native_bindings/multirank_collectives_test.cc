// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Two ranks of a compiled StableHLO program with collectives, on two local-task
// devices sharing one executor with one worker. Each rank runs on its own host
// thread, except in CooperativeSplitOnOneLoop; the default channel takes its
// rank from its device's provider.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <future>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "iree/async/util/proactor_pool.h"
#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/local_task/task_device.h"
#include "iree/hal/local/collective_world.h"
#include "iree/hal/local/loaders/embedded_elf_loader.h"
#include "iree/modules/hal/module.h"
#include "iree/modules/hal/types.h"
#include "iree/runtime/api.h"
#include "iree/task/api.h"
#include "iree/vm/bytecode/module.h"
#include "tests/e2e/native_bindings/cooperative_split_module_c.h"
#include "tests/e2e/native_bindings/multirank_collectives_module_c.h"

namespace {

constexpr int kRankCount = 2;

bool Check(iree_status_t status, const char* what) {
  if (iree_status_is_ok(status)) return true;
  std::fprintf(stderr, "%s: ", what);
  iree_status_fprint(stderr, status);
  iree_status_free(status);
  return false;
}

// One participant: its device, provider rank and session.
struct Rank {
  iree_hal_device_t* device = nullptr;
  iree_hal_channel_provider_t* provider = nullptr;
  iree_runtime_session_t* session = nullptr;
};

class Harness {
 public:
  bool Create();
  void Destroy();

  // Returns an Nx3 i32 view on |rank|'s device holding |values|.
  iree_hal_buffer_view_t* Input(int rank, const std::vector<int32_t>& values);
  bool ReadI32(int rank, iree_hal_buffer_view_t* view,
               std::vector<int32_t>* out);

  iree_vm_instance_t* vm_instance() {
    return iree_runtime_instance_vm_instance(instance_);
  }

  std::array<Rank, kRankCount> ranks;
  iree_hal_local_collective_world_t* world = nullptr;

 private:
  iree_runtime_instance_t* instance_ = nullptr;
  iree_task_executor_t* executor_ = nullptr;
  iree_hal_allocator_t* allocator_ = nullptr;
  iree_async_proactor_pool_t* proactor_pool_ = nullptr;
  iree_hal_executable_loader_t* loader_ = nullptr;
};

bool Harness::Create() {
  iree_allocator_t host = iree_allocator_system();
  iree_runtime_instance_options_t instance_options;
  iree_runtime_instance_options_initialize(&instance_options);
  if (!Check(iree_runtime_instance_create(&instance_options, host, &instance_),
             "instance")) {
    return false;
  }
  // One worker for both ranks: a rank waiting on its peer must yield it.
  iree_task_topology_t topology;
  iree_task_topology_initialize_from_group_count(1, &topology);
  iree_task_executor_options_t executor_options;
  iree_task_executor_options_initialize(&executor_options);
  iree_status_t status =
      iree_task_executor_create(executor_options, &topology, host, &executor_);
  iree_task_topology_deinitialize(&topology);
  if (!Check(status, "executor") ||
      !Check(iree_hal_allocator_create_heap(IREE_SV("heap"), host, host,
                                            &allocator_),
             "allocator") ||
      !Check(iree_async_proactor_pool_create(
                 iree_numa_node_count(), /*node_ids=*/nullptr,
                 iree_async_proactor_pool_options_default(), host,
                 &proactor_pool_),
             "proactor pool") ||
      !Check(iree_hal_embedded_elf_loader_create(/*plugin_manager=*/nullptr,
                                                 host, &loader_),
             "loader") ||
      !Check(iree_hal_local_collective_world_create(host, &world), "world")) {
    return false;
  }
  const auto* toc =
      iree_tests_e2e_native_bindings_multirank_collectives_create();
  const auto* cooperative_toc =
      iree_tests_e2e_native_bindings_cooperative_split_create();
  iree_hal_task_device_params_t params;
  iree_hal_task_device_params_initialize(&params);
  iree_hal_device_create_params_t create_params =
      iree_hal_device_create_params_default();
  create_params.proactor_pool = proactor_pool_;
  for (int r = 0; r < kRankCount; ++r) {
    Rank& rank = ranks[r];
    if (!Check(iree_hal_task_device_create(IREE_SV("local-task"), &params, 1,
                                           &executor_, 1, &loader_, allocator_,
                                           &create_params, host, &rank.device),
               "device")) {
      return false;
    }
    if (!Check(iree_hal_local_channel_provider_create(world, r, kRankCount,
                                                      host, &rank.provider),
               "provider")) {
      return false;
    }
    iree_hal_device_replace_channel_provider(rank.device, rank.provider);
    iree_runtime_session_options_t session_options;
    iree_runtime_session_options_initialize(&session_options);
    if (!Check(
            iree_runtime_session_create_with_device(
                instance_, &session_options, rank.device,
                iree_runtime_instance_host_allocator(instance_), &rank.session),
            "session") ||
        !Check(
            iree_runtime_session_append_bytecode_module_from_memory(
                rank.session, iree_make_const_byte_span(toc->data, toc->size),
                iree_allocator_null()),
            "module") ||
        !Check(iree_runtime_session_append_bytecode_module_from_memory(
                   rank.session,
                   iree_make_const_byte_span(cooperative_toc->data,
                                             cooperative_toc->size),
                   iree_allocator_null()),
               "cooperative module")) {
      return false;
    }
  }
  return true;
}

void Harness::Destroy() {
  for (Rank& rank : ranks) {
    if (rank.session) iree_runtime_session_release(rank.session);
    if (rank.device) iree_hal_device_release(rank.device);
    if (rank.provider) iree_hal_channel_provider_release(rank.provider);
    rank = Rank();
  }
  if (world) iree_hal_local_collective_world_release(world);
  world = nullptr;
  if (loader_) iree_hal_executable_loader_release(loader_);
  if (proactor_pool_) iree_async_proactor_pool_release(proactor_pool_);
  if (allocator_) iree_hal_allocator_release(allocator_);
  if (executor_) iree_task_executor_release(executor_);
  if (instance_) iree_runtime_instance_release(instance_);
  loader_ = nullptr;
  proactor_pool_ = nullptr;
  allocator_ = nullptr;
  executor_ = nullptr;
  instance_ = nullptr;
}

iree_hal_buffer_view_t* Harness::Input(int rank,
                                       const std::vector<int32_t>& values) {
  const iree_hal_dim_t dims[2] = {
      static_cast<iree_hal_dim_t>(values.size() / 3), 3};
  iree_hal_device_t* device = ranks[rank].device;
  iree_hal_buffer_view_t* view = nullptr;
  iree_hal_buffer_params_t params = {};
  params.usage = IREE_HAL_BUFFER_USAGE_DEFAULT | IREE_HAL_BUFFER_USAGE_MAPPING;
  params.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
  if (!Check(iree_hal_buffer_view_allocate_buffer_copy(
                 device, iree_hal_device_allocator(device), 2, dims,
                 IREE_HAL_ELEMENT_TYPE_SINT_32,
                 IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, params,
                 iree_make_const_byte_span(values.data(),
                                           values.size() * sizeof(int32_t)),
                 &view),
             "input")) {
    return nullptr;
  }
  return view;
}

bool Harness::ReadI32(int rank, iree_hal_buffer_view_t* view,
                      std::vector<int32_t>* out) {
  out->resize(iree_hal_buffer_view_element_count(view));
  return Check(
      iree_hal_device_transfer_d2h(
          ranks[rank].device, iree_hal_buffer_view_buffer(view),
          /*source_offset=*/0, out->data(), out->size() * sizeof(int32_t),
          IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT, iree_infinite_timeout()),
      "read");
}

struct RunResult {
  bool ok = false;
  std::vector<int32_t> gathered;
  std::vector<int32_t> sum;
  std::vector<int32_t> diff;
};

// Calls multirank.run on |rank| and blocks until it returns.
RunResult RunSync(Harness& harness, int rank,
                  const std::vector<int32_t>& input) {
  RunResult result;
  iree_runtime_call_t call;
  if (!Check(iree_runtime_call_initialize_by_name(
                 harness.ranks[rank].session, IREE_SV("multirank.run"), &call),
             "call")) {
    return result;
  }
  iree_hal_buffer_view_t* view = harness.Input(rank, input);
  bool ok = view &&
            Check(iree_runtime_call_inputs_push_back_buffer_view(&call, view),
                  "push input") &&
            Check(iree_runtime_call_invoke(&call, /*flags=*/0), "invoke");
  if (view) iree_hal_buffer_view_release(view);
  std::array<iree_hal_buffer_view_t*, 3> outputs = {};
  for (iree_hal_buffer_view_t*& output : outputs) {
    ok = ok &&
         Check(iree_runtime_call_outputs_pop_front_buffer_view(&call, &output),
               "pop output");
  }
  ok = ok && harness.ReadI32(rank, outputs[0], &result.gathered) &&
       harness.ReadI32(rank, outputs[1], &result.sum) &&
       harness.ReadI32(rank, outputs[2], &result.diff);
  for (iree_hal_buffer_view_t* output : outputs) {
    if (output) iree_hal_buffer_view_release(output);
  }
  iree_runtime_call_deinitialize(&call);
  result.ok = ok;
  return result;
}

void Print(const char* label, int rank, const std::vector<int32_t>& values) {
  std::fprintf(stderr, "  rank %d %s:", rank, label);
  for (int32_t value : values) std::fprintf(stderr, " %d", value);
  std::fprintf(stderr, "\n");
}

// Both ranks run a dynamic-shape subtract all-reduce of four rows: each
// rank's gather sends its runtime extent, and the fold runs in rank order.
bool DynamicSubtractAllReduce(Harness& harness) {
  const std::array<std::vector<int32_t>, kRankCount> inputs = {{
      {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
      {100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200},
  }};
  std::array<std::vector<int32_t>, kRankCount> diffs;
  std::array<bool, kRankCount> passed = {false, false};
  std::array<std::thread, kRankCount> threads;
  for (int r = 0; r < kRankCount; ++r) {
    threads[r] = std::thread([&, r] {
      iree_runtime_call_t call;
      if (!Check(iree_runtime_call_initialize_by_name(
                     harness.ranks[r].session, IREE_SV("multirank.run_dynamic"),
                     &call),
                 "call")) {
        return;
      }
      iree_hal_buffer_view_t* view = harness.Input(r, inputs[r]);
      iree_hal_buffer_view_t* output = nullptr;
      passed[r] =
          view &&
          Check(iree_runtime_call_inputs_push_back_buffer_view(&call, view),
                "push input") &&
          Check(iree_runtime_call_invoke(&call, /*flags=*/0), "invoke") &&
          Check(iree_runtime_call_outputs_pop_front_buffer_view(&call, &output),
                "pop output") &&
          harness.ReadI32(r, output, &diffs[r]);
      if (output) iree_hal_buffer_view_release(output);
      if (view) iree_hal_buffer_view_release(view);
      iree_runtime_call_deinitialize(&call);
    });
  }
  for (std::thread& thread : threads) thread.join();
  std::vector<int32_t> diff(inputs[0].size());
  for (size_t i = 0; i < diff.size(); ++i)
    diff[i] = inputs[0][i] - inputs[1][i];
  bool ok = true;
  for (int r = 0; r < kRankCount; ++r) {
    if (passed[r] && diffs[r] == diff) continue;
    ok = false;
    Print("diff", r, diffs[r]);
  }
  std::printf("DynamicSubtractAllReduce %s\n", ok ? "PASS" : "FAIL");
  return ok;
}

// Calls |name| on both ranks, each on its own thread, and reads every i32
// output. Returns false if any call fails.
bool RunBoth(Harness& harness, const char* name,
             const std::array<std::vector<int32_t>, kRankCount>& inputs,
             size_t output_count,
             std::array<std::vector<std::vector<int32_t>>, kRankCount>* out,
             std::optional<std::array<iree_hal_dim_t, 2>> expected_shape =
                 std::nullopt) {
  std::array<bool, kRankCount> passed = {false, false};
  std::array<std::thread, kRankCount> threads;
  for (int r = 0; r < kRankCount; ++r) {
    threads[r] = std::thread([&, r] {
      iree_runtime_call_t call;
      if (!Check(iree_runtime_call_initialize_by_name(
                     harness.ranks[r].session, iree_make_cstring_view(name),
                     &call),
                 "call")) {
        return;
      }
      iree_hal_buffer_view_t* view = harness.Input(r, inputs[r]);
      bool ok =
          view &&
          Check(iree_runtime_call_inputs_push_back_buffer_view(&call, view),
                "push input") &&
          Check(iree_runtime_call_invoke(&call, /*flags=*/0), "invoke");
      (*out)[r].resize(output_count);
      for (size_t i = 0; ok && i < output_count; ++i) {
        iree_hal_buffer_view_t* output = nullptr;
        ok = Check(
            iree_runtime_call_outputs_pop_front_buffer_view(&call, &output),
            "pop output");
        if (ok && expected_shape) {
          ok =
              iree_hal_buffer_view_shape_rank(output) == 2 &&
              iree_hal_buffer_view_shape_dim(output, 0) ==
                  (*expected_shape)[0] &&
              iree_hal_buffer_view_shape_dim(output, 1) == (*expected_shape)[1];
        }
        ok = ok && harness.ReadI32(r, output, &(*out)[r][i]);
        if (output) iree_hal_buffer_view_release(output);
      }
      if (view) iree_hal_buffer_view_release(view);
      iree_runtime_call_deinitialize(&call);
      passed[r] = ok;
    });
  }
  for (std::thread& thread : threads) thread.join();
  return passed[0] && passed[1];
}

// Runtime extents determine both transport counts and the split/concat shape.
bool DynamicShapeCollectives(Harness& harness) {
  const std::array<std::vector<int32_t>, kRankCount> inputs = {{
      {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
      {100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111},
  }};
  std::array<std::vector<std::vector<int32_t>>, kRankCount> outputs;
  bool ok = RunBoth(harness, "multirank.dynamic_gather", inputs, 1, &outputs,
                    std::array<iree_hal_dim_t, 2>{8, 3});
  std::vector<int32_t> gathered = inputs[0];
  gathered.insert(gathered.end(), inputs[1].begin(), inputs[1].end());
  for (int rank = 0; rank < kRankCount && ok; ++rank) {
    ok = outputs[rank][0] == gathered;
  }
  ok = ok && RunBoth(harness, "multirank.dynamic_split_concat", inputs, 1,
                     &outputs, std::array<iree_hal_dim_t, 2>{2, 6});
  for (int rank = 0; rank < kRankCount && ok; ++rank) {
    std::vector<int32_t> expected;
    for (int row = 0; row < 2; ++row) {
      int offset = (rank * 2 + row) * 3;
      for (const auto& input : inputs) {
        expected.insert(expected.end(), input.begin() + offset,
                        input.begin() + offset + 3);
      }
    }
    ok = outputs[rank][0] == expected;
  }
  std::printf("DynamicShapeCollectives %s\n", ok ? "PASS" : "FAIL");
  return ok;
}

// Bool all-gather, complex all-to-all, f8 broadcast and a subtract
// reduce-scatter on two ranks, each checked exactly.
bool TypedCollectives(Harness& harness) {
  const std::array<std::vector<int32_t>, kRankCount> inputs = {{
      {1, -2, 3, -4, 5, -6},
      {-10, 20, -30, 40, -50, 60},
  }};
  std::array<std::vector<std::vector<int32_t>>, kRankCount> outputs;
  bool ok = RunBoth(harness, "multirank.run_types", inputs, 11, &outputs);
  std::vector<int32_t> mask;
  for (int r = 0; r < kRankCount; ++r) {
    for (int32_t value : inputs[r]) mask.push_back(value > 0 ? 1 : 0);
  }
  for (int r = 0; ok && r < kRankCount; ++r) {
    // All-to-all: rank r receives row r of every rank, in rank order.
    std::vector<int32_t> real;
    for (int source = 0; source < kRankCount; ++source) {
      real.insert(real.end(), inputs[source].begin() + 3 * r,
                  inputs[source].begin() + 3 * r + 3);
    }
    std::vector<int32_t> imag;
    for (int32_t value : real) imag.push_back(2 * value);
    // Reduce-scatter: rank r keeps row r of rank 0 minus rank 1.
    std::vector<int32_t> scattered;
    // Promoted reduce-scatter: rank r keeps row r of the sum.
    std::vector<int32_t> summed;
    for (int i = 3 * r; i < 3 * r + 3; ++i) {
      scattered.push_back(inputs[0][i] - inputs[1][i]);
      summed.push_back(inputs[0][i] + inputs[1][i]);
    }
    // Complex sum: real parts add, and the imaginary parts are twice them.
    std::vector<int32_t> complex_real;
    std::vector<int32_t> complex_imag;
    for (size_t i = 0; i < inputs[0].size(); ++i) {
      complex_real.push_back(inputs[0][i] + inputs[1][i]);
      complex_imag.push_back(2 * (inputs[0][i] + inputs[1][i]));
    }
    // Integer and boolean XOR all-reduces.
    std::vector<int32_t> xored;
    std::vector<int32_t> mask_xored;
    // f8 subtract all-reduce: rank 0's mask minus rank 1's.
    std::vector<int32_t> mask_diff;
    for (size_t i = 0; i < inputs[0].size(); ++i) {
      xored.push_back(inputs[0][i] ^ inputs[1][i]);
      mask_xored.push_back(mask[i] ^ mask[inputs[0].size() + i]);
      mask_diff.push_back(mask[i] - mask[inputs[0].size() + i]);
    }
    const std::vector<std::vector<int32_t>> expected = {
        mask,         real,         imag,  inputs[0],  scattered, summed,
        complex_real, complex_imag, xored, mask_xored, mask_diff};
    for (size_t i = 0; i < expected.size(); ++i) {
      if (outputs[r][i] == expected[i]) continue;
      ok = false;
      Print(("output " + std::to_string(i)).c_str(), r, outputs[r][i]);
    }
  }
  std::printf("TypedCollectives %s\n", ok ? "PASS" : "FAIL");
  return ok;
}

// Rooted collectives on two ranks: a static-root broadcast and reduce rooted
// at rank 1, a variadic broadcast with per-result dynamic roots, and a
// dynamic-root subtract reduce; non-root ranks of a reduce receive zeros.
bool RootedCollectives(Harness& harness) {
  const std::array<std::vector<int32_t>, kRankCount> inputs = {{
      {1, -2, 3, -4, 5, -6},
      {-10, 20, -30, 40, -50, 60},
  }};
  std::array<std::vector<std::vector<int32_t>>, kRankCount> outputs;
  bool ok = RunBoth(harness, "multirank.run_roots", inputs, 5, &outputs);
  std::vector<int32_t> sum(6), diff(6);
  for (size_t i = 0; i < sum.size(); ++i) {
    sum[i] = inputs[0][i] + inputs[1][i];
    diff[i] = inputs[0][i] - inputs[1][i];
  }
  const std::vector<int32_t> zeros(6, 0);
  for (int r = 0; ok && r < kRankCount; ++r) {
    const std::vector<std::vector<int32_t>> expected = {
        inputs[1], r == 1 ? sum : zeros, inputs[1], inputs[0],
        r == 1 ? diff : zeros};
    for (size_t i = 0; i < expected.size(); ++i) {
      if (outputs[r][i] == expected[i]) continue;
      ok = false;
      Print(("output " + std::to_string(i)).c_str(), r, outputs[r][i]);
    }
  }
  std::printf("RootedCollectives %s\n", ok ? "PASS" : "FAIL");
  return ok;
}

// Rank 1, first in [[1, 0]], is the root and rank 0 receives zeros. With one
// partition the flattened ids equal the replica ids; the lit cases with a 2x2
// grid pin the flattening.
bool GlobalIdReduce(Harness& harness) {
  const std::array<std::vector<int32_t>, kRankCount> inputs = {{
      {1, -2, 3, -4, 5, -6},
      {-10, 20, -30, 40, -50, 60},
  }};
  std::array<std::vector<std::vector<int32_t>>, kRankCount> outputs;
  bool ok =
      RunBoth(harness, "multirank.run_global_reduce", inputs, 1, &outputs);
  std::vector<int32_t> sum(6);
  for (size_t i = 0; i < sum.size(); ++i) {
    sum[i] = inputs[0][i] + inputs[1][i];
  }
  const std::vector<int32_t> zeros(6, 0);
  for (int r = 0; ok && r < kRankCount; ++r) {
    const std::vector<int32_t>& expected = r == 1 ? sum : zeros;
    if (outputs[r][0] == expected) continue;
    ok = false;
    Print("output 0", r, outputs[r][0]);
  }
  std::printf("GlobalIdReduce %s\n", ok ? "PASS" : "FAIL");
  return ok;
}

// A broadcast whose only group holds rank 0 leaves rank 1 outside every group,
// where it receives zeros.
bool OutsideEveryGroup(Harness& harness) {
  const std::array<std::vector<int32_t>, kRankCount> inputs = {{
      {1, -2, 3, -4, 5, -6},
      {-10, 20, -30, 40, -50, 60},
  }};
  std::array<std::vector<std::vector<int32_t>>, kRankCount> outputs;
  bool ok = RunBoth(harness, "multirank.run_outside", inputs, 1, &outputs);
  const std::vector<int32_t> zeros(6, 0);
  for (int r = 0; ok && r < kRankCount; ++r) {
    const std::vector<int32_t>& expected = r == 0 ? inputs[0] : zeros;
    if (outputs[r][0] == expected) continue;
    ok = false;
    Print("output 0", r, outputs[r][0]);
  }
  std::printf("OutsideEveryGroup %s\n", ok ? "PASS" : "FAIL");
  return ok;
}

bool QuantizedReductions(Harness& harness) {
  const std::array<std::vector<int32_t>, kRankCount> inputs = {{
      {1, -2, 3, -4, 5, -6},
      {-10, 20, -30, 40, -50, 60},
  }};
  std::array<std::vector<std::vector<int32_t>>, kRankCount> outputs;
  bool ok = RunBoth(harness, "multirank.run_quantized", inputs, 3, &outputs);
  std::vector<int32_t> sum(6);
  for (size_t i = 0; i < sum.size(); ++i) {
    sum[i] = inputs[0][i] + inputs[1][i];
  }
  const std::vector<int32_t> zeros(6, 0);
  for (int r = 0; ok && r < kRankCount; ++r) {
    const std::vector<std::vector<int32_t>> expected = {
        sum, r == 1 ? inputs[0] : zeros, r == 1 ? inputs[1] : zeros};
    for (size_t i = 0; i < expected.size(); ++i) {
      if (outputs[r][i] == expected[i]) continue;
      ok = false;
      Print(("output " + std::to_string(i)).c_str(), r, outputs[r][i]);
    }
  }
  std::printf("QuantizedReductions %s\n", ok ? "PASS" : "FAIL");
  return ok;
}

bool CheckedReducers(Harness& harness) {
  const std::array<std::vector<int32_t>, kRankCount> inputs = {{
      {1, 2, 3, 4, 5, 6},
      {10, 1, 30, 2, 50, 3},
  }};
  std::array<std::vector<std::vector<int32_t>>, kRankCount> outputs;
  bool ok = RunBoth(harness, "multirank.run_checked", inputs, 2, &outputs);
  std::vector<int32_t> sum, nested;
  for (size_t i = 0; i < inputs[0].size(); ++i) {
    const int32_t a = inputs[0][i];
    const int32_t b = inputs[1][i];
    sum.push_back(a + b);
    nested.push_back(a > b ? a + 1 : b + 2);
  }
  for (int r = 0; ok && r < kRankCount; ++r) {
    const std::vector<std::vector<int32_t>> expected = {sum, nested};
    for (size_t i = 0; i < expected.size(); ++i) {
      if (outputs[r][i] == expected[i]) continue;
      ok = false;
      Print(("output " + std::to_string(i)).c_str(), r, outputs[r][i]);
    }
  }
  std::printf("CheckedReducers %s\n", ok ? "PASS" : "FAIL");
  return ok;
}

// A negative accumulator fails the reducer's assertion on both ranks.
bool FailedReducerAssertion(Harness& harness) {
  const std::array<std::vector<int32_t>, kRankCount> inputs = {{
      {1, -2, 3, 4, 5, 6},
      {10, 1, 30, 2, 50, 3},
  }};
  std::array<iree_status_code_t, kRankCount> codes = {IREE_STATUS_OK,
                                                      IREE_STATUS_OK};
  std::array<std::thread, kRankCount> threads;
  for (int r = 0; r < kRankCount; ++r) {
    threads[r] = std::thread([&, r] {
      iree_runtime_call_t call;
      if (!Check(iree_runtime_call_initialize_by_name(
                     harness.ranks[r].session, IREE_SV("multirank.run_checked"),
                     &call),
                 "call")) {
        return;
      }
      iree_hal_buffer_view_t* view = harness.Input(r, inputs[r]);
      iree_status_t status =
          view ? iree_runtime_call_inputs_push_back_buffer_view(&call, view)
               : iree_make_status(IREE_STATUS_INTERNAL, "input");
      if (iree_status_is_ok(status)) {
        status = iree_runtime_call_invoke(&call, /*flags=*/0);
      }
      codes[r] = iree_status_code(status);
      iree_status_free(status);
      if (view) iree_hal_buffer_view_release(view);
      iree_runtime_call_deinitialize(&call);
    });
  }
  for (std::thread& thread : threads) thread.join();
  const bool ok = codes[0] == IREE_STATUS_FAILED_PRECONDITION &&
                  codes[1] == IREE_STATUS_FAILED_PRECONDITION;
  std::printf("FailedReducerAssertion %s (%s, %s)\n", ok ? "PASS" : "FAIL",
              iree_status_code_string(codes[0]),
              iree_status_code_string(codes[1]));
  return ok;
}

// Both ranks run the program twice with new inputs: each call posts fresh
// rounds, and the subtract fold runs in rank order on both ranks.
bool TwoRankAllGatherAndSum(Harness& harness) {
  const std::array<std::array<std::vector<int32_t>, kRankCount>, 2> passes = {{
      {{{1, 2, 3, 4, 5, 6}, {10, 20, 30, 40, 50, 60}}},
      {{{7, 8, 9, 10, 11, 12}, {100, 200, 300, 400, 500, 600}}},
  }};
  bool ok = true;
  for (const auto& inputs : passes) {
    std::array<RunResult, kRankCount> results;
    std::array<std::thread, kRankCount> threads;
    for (int r = 0; r < kRankCount; ++r) {
      threads[r] =
          std::thread([&, r] { results[r] = RunSync(harness, r, inputs[r]); });
    }
    for (std::thread& thread : threads) thread.join();
    std::vector<int32_t> gathered = inputs[0];
    gathered.insert(gathered.end(), inputs[1].begin(), inputs[1].end());
    std::vector<int32_t> sum(inputs[0].size());
    std::vector<int32_t> diff(inputs[0].size());
    for (size_t i = 0; i < sum.size(); ++i) {
      sum[i] = inputs[0][i] + inputs[1][i];
      diff[i] = inputs[0][i] - inputs[1][i];
    }
    for (int r = 0; r < kRankCount; ++r) {
      const RunResult& result = results[r];
      if (result.ok && result.gathered == gathered && result.sum == sum &&
          result.diff == diff) {
        continue;
      }
      ok = false;
      Print("gathered", r, result.gathered);
      Print("sum", r, result.sum);
      Print("diff", r, result.diff);
    }
  }
  std::printf("TwoRankAllGatherAndSum %s\n", ok ? "PASS" : "FAIL");
  return ok;
}

// Both ranks send, then receive the other's tensor after a joined token.
bool DeviceSendRecvTokens(Harness& harness) {
  const std::array<std::vector<int32_t>, kRankCount> inputs = {{
      {1, 2, 3, 4, 5, 6},
      {-10, -20, -30, -40, -50, -60},
  }};
  std::array<std::vector<std::vector<int32_t>>, kRankCount> outputs;
  bool ok = RunBoth(harness, "multirank.exchange", inputs, 1, &outputs);
  for (int r = 0; ok && r < kRankCount; ++r) {
    ok = outputs[r][0] == inputs[1 - r];
  }
  if (!ok) {
    for (int r = 0; r < kRankCount; ++r) {
      if (!outputs[r].empty()) Print("received", r, outputs[r][0]);
    }
  }
  std::printf("DeviceSendRecvTokens %s\n", ok ? "PASS" : "FAIL");
  return ok;
}

// Rank 0 sends rank 1 an empty message; then both payloads of each rank reach
// the other in order.
bool EmptyTransfer(Harness& harness) {
  const std::array<std::vector<int32_t>, kRankCount> inputs = {{
      {7, 8, 9, 10, 11, 12},
      {-1, -2, -3, -4, -5, -6},
  }};
  std::array<std::vector<std::vector<int32_t>>, kRankCount> outputs;
  bool ok =
      RunBoth(harness, "multirank.empty_then_variadic", inputs, 2, &outputs);
  for (int r = 0; ok && r < kRankCount; ++r) {
    const std::vector<int32_t>& peer = inputs[1 - r];
    ok = outputs[r][0] == peer &&
         outputs[r][1] == std::vector<int32_t>(peer.begin(), peer.begin() + 3);
  }
  if (!ok) {
    for (int r = 0; r < kRankCount; ++r) {
      for (const std::vector<int32_t>& output : outputs[r]) {
        Print("received", r, output);
      }
    }
  }
  std::printf("EmptyTransfer %s\n", ok ? "PASS" : "FAIL");
  return ok;
}

constexpr iree_duration_t kTimeoutMs = 10000;

// Returns a fence reaching 1 on a fresh semaphore of |rank|'s device.
iree_hal_fence_t* NewFence(Harness& harness, int rank) {
  iree_hal_semaphore_t* semaphore = nullptr;
  if (!Check(iree_hal_semaphore_create(
                 harness.ranks[rank].device, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
                 IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &semaphore),
             "semaphore")) {
    return nullptr;
  }
  iree_hal_fence_t* fence = nullptr;
  iree_status_t status =
      iree_hal_fence_create_at(semaphore, 1, iree_allocator_system(), &fence);
  iree_hal_semaphore_release(semaphore);
  return Check(status, "fence") ? fence : nullptr;
}

bool WaitFence(iree_hal_fence_t* fence, const char* what) {
  return Check(iree_hal_fence_wait(fence, iree_make_timeout_ms(kTimeoutMs),
                                   IREE_ASYNC_WAIT_FLAG_NONE),
               what);
}

bool IsPending(iree_hal_fence_t* fence) {
  iree_status_t status = iree_hal_fence_query(fence);
  const bool pending = iree_status_code(status) == IREE_STATUS_DEFERRED;
  iree_status_free(status);
  return pending;
}

// Starts |name| on |rank| with coarse fences; the call returns before its work
// completes. |call| holds the outputs until deinitialized.
bool CallAsync(Harness& harness, int rank, const char* name,
               const std::vector<int32_t>& input, iree_hal_fence_t* wait,
               iree_hal_fence_t* signal, iree_runtime_call_t* call) {
  if (!Check(
          iree_runtime_call_initialize_by_name(
              harness.ranks[rank].session, iree_make_cstring_view(name), call),
          "call")) {
    return false;
  }
  iree_hal_buffer_view_t* view = harness.Input(rank, input);
  iree_vm_ref_t wait_ref = iree_hal_fence_retain_ref(wait);
  iree_vm_ref_t signal_ref = iree_hal_fence_retain_ref(signal);
  iree_vm_list_t* inputs = iree_runtime_call_inputs(call);
  bool ok =
      view &&
      Check(iree_runtime_call_inputs_push_back_buffer_view(call, view),
            "push input") &&
      Check(iree_vm_list_push_ref_move(inputs, &wait_ref), "push wait") &&
      Check(iree_vm_list_push_ref_move(inputs, &signal_ref), "push signal") &&
      Check(iree_runtime_call_invoke(call, /*flags=*/0), "invoke");
  iree_vm_ref_release(&wait_ref);
  iree_vm_ref_release(&signal_ref);
  if (view) iree_hal_buffer_view_release(view);
  return ok;
}

bool ReadAsyncOutput(Harness& harness, int rank, iree_runtime_call_t* call,
                     std::vector<int32_t>* out) {
  iree_hal_buffer_view_t* view = nullptr;
  bool ok = Check(iree_runtime_call_outputs_pop_front_buffer_view(call, &view),
                  "pop output") &&
            harness.ReadI32(rank, view, out);
  if (view) iree_hal_buffer_view_release(view);
  return ok;
}

// Rank 0 starts its all-reduce, then independent work that completes on the
// one shared worker while the all-reduce waits. Only then does rank 1 start.
bool SharedWorkerAsyncProgress(Harness& harness) {
  const std::array<std::vector<int32_t>, kRankCount> inputs = {{
      {1, 2, 3, 4, 5, 6},
      {10, 20, 30, 40, 50, 60},
  }};
  std::promise<void> rank0_started;
  std::future<void> started = rank0_started.get_future();
  std::array<bool, kRankCount> passed = {false, false};
  std::array<std::vector<int32_t>, kRankCount> sums;
  std::vector<int32_t> scaled;
  bool waited_while_scaling = false;
  std::thread rank0([&] {
    iree_runtime_call_t reduce = {};
    iree_runtime_call_t scale = {};
    iree_hal_fence_t* reduced = NewFence(harness, 0);
    iree_hal_fence_t* scale_done = NewFence(harness, 0);
    bool ok = reduced && scale_done &&
              CallAsync(harness, 0, "multirank.run_async", inputs[0],
                        /*wait=*/nullptr, reduced, &reduce) &&
              CallAsync(harness, 0, "multirank.scale_async", inputs[0],
                        /*wait=*/nullptr, scale_done, &scale) &&
              WaitFence(scale_done, "scale") &&
              ReadAsyncOutput(harness, 0, &scale, &scaled);
    waited_while_scaling = ok && IsPending(reduced);
    rank0_started.set_value();
    passed[0] = ok && WaitFence(reduced, "rank 0 reduce") &&
                ReadAsyncOutput(harness, 0, &reduce, &sums[0]);
    iree_runtime_call_deinitialize(&reduce);
    iree_runtime_call_deinitialize(&scale);
    if (reduced) iree_hal_fence_release(reduced);
    if (scale_done) iree_hal_fence_release(scale_done);
  });
  std::thread rank1([&] {
    started.wait();
    iree_runtime_call_t reduce = {};
    iree_hal_fence_t* reduced = NewFence(harness, 1);
    passed[1] = reduced &&
                CallAsync(harness, 1, "multirank.run_async", inputs[1],
                          /*wait=*/nullptr, reduced, &reduce) &&
                WaitFence(reduced, "rank 1 reduce") &&
                ReadAsyncOutput(harness, 1, &reduce, &sums[1]);
    iree_runtime_call_deinitialize(&reduce);
    if (reduced) iree_hal_fence_release(reduced);
  });
  rank0.join();
  rank1.join();
  const std::vector<int32_t> sum = {11, 22, 33, 44, 55, 66};
  const bool ok = passed[0] && passed[1] && waited_while_scaling &&
                  scaled == std::vector<int32_t>({3, 6, 9, 12, 15, 18}) &&
                  sums[0] == sum && sums[1] == sum;
  if (!ok) {
    std::fprintf(stderr, "  waited while scaling: %d\n", waited_while_scaling);
    Print("scaled", 0, scaled);
    Print("sum", 0, sums[0]);
    Print("sum", 1, sums[1]);
  }
  std::printf("SharedWorkerAsyncProgress %s\n", ok ? "PASS" : "FAIL");
  return ok;
}

// Waits on |fence| and returns its status code.
iree_status_code_t FenceCode(iree_hal_fence_t* fence) {
  iree_status_t status = iree_hal_fence_wait(
      fence, iree_make_timeout_ms(kTimeoutMs), IREE_ASYNC_WAIT_FLAG_NONE);
  const iree_status_code_t code = iree_status_code(status);
  iree_status_free(status);
  return code;
}

// Starts rank 0's all-reduce and then independent work behind it on the one
// worker; once that work is done, rank 0 waits in its round. Returns true if
// the all-reduce is still pending then.
bool StartWaitingAllReduce(Harness& harness, iree_runtime_call_t* reduce,
                           iree_hal_fence_t* reduced) {
  iree_runtime_call_t scale = {};
  iree_hal_fence_t* scale_done = NewFence(harness, 0);
  bool ok = scale_done &&
            CallAsync(harness, 0, "multirank.run_async", {1, 2, 3, 4, 5, 6},
                      /*wait=*/nullptr, reduced, reduce) &&
            CallAsync(harness, 0, "multirank.scale_async", {1, 2, 3, 4, 5, 6},
                      /*wait=*/nullptr, scale_done, &scale) &&
            WaitFence(scale_done, "scale") && IsPending(reduced);
  iree_runtime_call_deinitialize(&scale);
  if (scale_done) iree_hal_fence_release(scale_done);
  return ok;
}

// Rank 1 is abandoned while rank 0 waits in its all-reduce: rank 0's fence
// fails with rank 1's status.
bool AbortWaitingPeer(Harness& harness) {
  iree_runtime_call_t reduce = {};
  iree_hal_fence_t* reduced = NewFence(harness, 0);
  const bool waiting =
      reduced && StartWaitingAllReduce(harness, &reduce, reduced);
  iree_hal_local_collective_participant_abort(
      harness.ranks[1].provider,
      iree_make_status(IREE_STATUS_ABORTED, "rank 1 abandoned"));
  const iree_status_code_t code =
      waiting ? FenceCode(reduced) : IREE_STATUS_UNKNOWN;
  const bool ok = waiting && code == IREE_STATUS_ABORTED;
  if (!ok) {
    std::fprintf(stderr, "  waiting: %d, rank 0 fence: %s\n", waiting,
                 iree_status_code_string(code));
  }
  iree_runtime_call_deinitialize(&reduce);
  if (reduced) iree_hal_fence_release(reduced);
  std::printf("AbortWaitingPeer %s\n", ok ? "PASS" : "FAIL");
  return ok;
}

// The harness tears down while rank 0 waits in its all-reduce and rank 1 never
// arrives: teardown returns and rank 0's fence fails.
bool TeardownWithWaitingPeer(Harness& harness) {
  iree_runtime_call_t reduce = {};
  iree_hal_fence_t* reduced = NewFence(harness, 0);
  const bool waiting =
      reduced && StartWaitingAllReduce(harness, &reduce, reduced);
  iree_runtime_call_deinitialize(&reduce);
  harness.Destroy();
  const iree_status_code_t code =
      waiting ? FenceCode(reduced) : IREE_STATUS_UNKNOWN;
  const bool ok = waiting && code != IREE_STATUS_OK &&
                  code != IREE_STATUS_DEADLINE_EXCEEDED;
  if (!ok) {
    std::fprintf(stderr, "  waiting: %d, rank 0 fence: %s\n", waiting,
                 iree_status_code_string(code));
  }
  if (reduced) iree_hal_fence_release(reduced);
  std::printf("TeardownWithWaitingPeer %s\n", ok ? "PASS" : "FAIL");
  return ok;
}

// Rank 0's submitted program fails before its all-reduce (its wait fence
// fails after submission): rank 1, already waiting in the round, fails with
// rank 0's status.
bool FailedWaitFailsPeer(Harness& harness) {
  iree_runtime_call_t reduce0 = {};
  iree_runtime_call_t reduce1 = {};
  iree_hal_fence_t* reduced0 = NewFence(harness, 0);
  iree_hal_fence_t* reduced1 = NewFence(harness, 1);
  iree_hal_semaphore_t* gate = nullptr;
  iree_hal_fence_t* gate_fence = nullptr;
  bool ok =
      reduced0 && reduced1 &&
      Check(iree_hal_semaphore_create(harness.ranks[0].device,
                                      IREE_HAL_QUEUE_AFFINITY_ANY, 0,
                                      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &gate),
            "gate") &&
      Check(iree_hal_fence_create_at(gate, 1, iree_allocator_system(),
                                     &gate_fence),
            "gate fence") &&
      CallAsync(harness, 1, "multirank.run_async", {10, 20, 30, 40, 50, 60},
                /*wait=*/nullptr, reduced1, &reduce1);
  ok = ok && CallAsync(harness, 0, "multirank.run_async", {1, 2, 3, 4, 5, 6},
                       gate_fence, reduced0, &reduce0);
  if (ok) {
    iree_hal_semaphore_fail(gate,
                            iree_make_status(IREE_STATUS_DATA_LOSS, "rank 0"));
  }
  const iree_status_code_t code =
      ok ? FenceCode(reduced1) : IREE_STATUS_UNKNOWN;
  ok = ok && code == IREE_STATUS_DATA_LOSS;
  if (!ok) {
    std::fprintf(stderr, "  rank 1 fence: %s\n", iree_status_code_string(code));
  }
  if (reduced0) iree_status_ignore(iree_hal_fence_query(reduced0));
  iree_runtime_call_deinitialize(&reduce0);
  iree_runtime_call_deinitialize(&reduce1);
  if (gate_fence) iree_hal_fence_release(gate_fence);
  if (gate) iree_hal_semaphore_release(gate);
  if (reduced0) iree_hal_fence_release(reduced0);
  if (reduced1) iree_hal_fence_release(reduced1);
  std::printf("FailedWaitFailsPeer %s\n", ok ? "PASS" : "FAIL");
  return ok;
}

// Calls |name| on |rank| with |input| and the token |fence|; returns the
// status code of the invocation.
iree_status_code_t CallWithToken(Harness& harness, int rank, const char* name,
                                 const std::vector<int32_t>& input,
                                 iree_hal_fence_t* fence) {
  iree_runtime_call_t call;
  if (!Check(
          iree_runtime_call_initialize_by_name(
              harness.ranks[rank].session, iree_make_cstring_view(name), &call),
          "call")) {
    return IREE_STATUS_UNKNOWN;
  }
  iree_hal_buffer_view_t* view = harness.Input(rank, input);
  iree_vm_ref_t fence_ref = iree_hal_fence_retain_ref(fence);
  iree_status_t status =
      iree_runtime_call_inputs_push_back_buffer_view(&call, view);
  if (iree_status_is_ok(status)) {
    status =
        iree_vm_list_push_ref_move(iree_runtime_call_inputs(&call), &fence_ref);
  }
  if (iree_status_is_ok(status)) {
    status = iree_runtime_call_invoke(&call, /*flags=*/0);
  }
  const iree_status_code_t code = iree_status_code(status);
  iree_status_free(status);
  iree_vm_ref_release(&fence_ref);
  if (view) iree_hal_buffer_view_release(view);
  iree_runtime_call_deinitialize(&call);
  return code;
}

// Rank 0's incoming token has failed: its transfers never run, and rank 1's
// receive fails with rank 0's status.
bool TransferFailure(Harness& harness) {
  iree_hal_semaphore_t* gate = nullptr;
  iree_hal_semaphore_t* open = nullptr;
  iree_hal_fence_t* failed = nullptr;
  iree_hal_fence_t* ready = nullptr;
  bool ok =
      Check(iree_hal_semaphore_create(harness.ranks[0].device,
                                      IREE_HAL_QUEUE_AFFINITY_ANY, 0,
                                      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &gate),
            "gate") &&
      Check(iree_hal_semaphore_create(harness.ranks[1].device,
                                      IREE_HAL_QUEUE_AFFINITY_ANY, 0,
                                      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &open),
            "open") &&
      Check(iree_hal_fence_create_at(gate, 1, iree_allocator_system(), &failed),
            "failed fence") &&
      Check(iree_hal_fence_create_at(open, 0, iree_allocator_system(), &ready),
            "ready fence");
  std::array<iree_status_code_t, kRankCount> codes = {IREE_STATUS_UNKNOWN,
                                                      IREE_STATUS_UNKNOWN};
  if (ok) {
    iree_hal_semaphore_fail(gate,
                            iree_make_status(IREE_STATUS_DATA_LOSS, "rank 0"));
    std::array<std::thread, kRankCount> threads;
    for (int r = 0; r < kRankCount; ++r) {
      threads[r] = std::thread([&, r] {
        codes[r] = CallWithToken(harness, r, "multirank.transfer_after",
                                 {1, 2, 3, 4, 5, 6}, r == 0 ? failed : ready);
      });
    }
    for (std::thread& thread : threads) thread.join();
  }
  ok = ok && codes[0] == IREE_STATUS_DATA_LOSS &&
       codes[1] == IREE_STATUS_DATA_LOSS;
  if (!ok) {
    std::fprintf(stderr, "  rank 0: %s, rank 1: %s\n",
                 iree_status_code_string(codes[0]),
                 iree_status_code_string(codes[1]));
  }
  if (ready) iree_hal_fence_release(ready);
  if (failed) iree_hal_fence_release(failed);
  if (open) iree_hal_semaphore_release(open);
  if (gate) iree_hal_semaphore_release(gate);
  std::printf("TransferFailure %s\n", ok ? "PASS" : "FAIL");
  return ok;
}

// Rank 0 sends and returns before rank 1 starts its receive; the message
// waits on the channel for it.
bool LateReceiver(Harness& harness) {
  const std::vector<int32_t> sent = {3, 1, 4, 1, 5, 9};
  iree_runtime_call_t calls[kRankCount] = {};
  iree_hal_fence_t* done[kRankCount] = {NewFence(harness, 0),
                                        NewFence(harness, 1)};
  std::array<std::vector<int32_t>, kRankCount> received;
  bool ok = done[0] && done[1] &&
            CallAsync(harness, 0, "multirank.one_way", sent,
                      /*wait=*/nullptr, done[0], &calls[0]) &&
            WaitFence(done[0], "rank 0") &&
            ReadAsyncOutput(harness, 0, &calls[0], &received[0]);
  iree_runtime_call_deinitialize(&calls[0]);
  ok = ok &&
       CallAsync(harness, 1, "multirank.one_way", {0, 0, 0, 0, 0, 0},
                 /*wait=*/nullptr, done[1], &calls[1]) &&
       WaitFence(done[1], "rank 1") &&
       ReadAsyncOutput(harness, 1, &calls[1], &received[1]);
  ok = ok && received[0] == std::vector<int32_t>(6, 0) && received[1] == sent;
  if (!ok) {
    Print("received", 0, received[0]);
    Print("received", 1, received[1]);
  }
  iree_runtime_call_deinitialize(&calls[1]);
  for (iree_hal_fence_t* fence : done) {
    if (fence) iree_hal_fence_release(fence);
  }
  std::printf("LateReceiver %s\n", ok ? "PASS" : "FAIL");
  return ok;
}

// A loop on the calling thread. It runs queued calls and resolved waits in
// order and blocks on a wait only when every queued operation waits.
class CooperativeLoop {
 public:
  iree_vm_loop_t loop() { return {this, Ctl}; }

  // Number of waits the loop has been asked to perform.
  size_t wait_count() const { return wait_count_; }

  // Runs until nothing is queued; returns the first failure a callback gave.
  iree_status_t Run(iree_time_t deadline_ns) {
    iree_status_t failure = iree_ok_status();
    size_t deferred = 0;
    while (!items_.empty()) {
      Item item = std::move(items_.front());
      items_.pop_front();
      iree_status_t status = iree_ok_status();
      if (!item.waits.empty()) {
        status = Poll(item);
        if (iree_status_is_deferred(status)) {
          if (++deferred <= items_.size()) {
            items_.push_back(std::move(item));
            continue;
          }
          // Every queued operation waits: block on this one.
          status = iree_wait_source_wait_one(
              item.waits.front(),
              iree_make_deadline(std::min(item.deadline_ns, deadline_ns)));
          items_.push_front(std::move(item));
          if (!iree_status_is_ok(status)) {
            Item failed = std::move(items_.front());
            items_.pop_front();
            Record(&failure, failed.callback.fn(failed.callback.user_data,
                                                loop(), status));
          }
          deferred = 0;
          continue;
        }
      }
      deferred = 0;
      Record(&failure,
             item.callback.fn(item.callback.user_data, loop(), status));
    }
    return failure;
  }

 private:
  struct Item {
    iree_vm_loop_callback_t callback;
    std::vector<iree_wait_source_t> waits;
    bool any = false;
    iree_time_t deadline_ns = IREE_TIME_INFINITE_FUTURE;
  };

  static void Record(iree_status_t* failure, iree_status_t status) {
    if (iree_status_is_ok(*failure)) {
      *failure = status;
    } else {
      iree_status_ignore(status);
    }
  }

  // OK once the wait is satisfied, DEFERRED while it is not, else its failure.
  static iree_status_t Poll(const Item& item) {
    size_t resolved = 0;
    for (const iree_wait_source_t& wait : item.waits) {
      iree_status_code_t code = IREE_STATUS_OK;
      IREE_RETURN_IF_ERROR(iree_wait_source_query(wait, &code));
      if (code == IREE_STATUS_OK) {
        if (item.any) return iree_ok_status();
        ++resolved;
      } else if (code != IREE_STATUS_DEFERRED) {
        return iree_status_from_code(code);
      }
    }
    return resolved == item.waits.size()
               ? iree_ok_status()
               : iree_status_from_code(IREE_STATUS_DEFERRED);
  }

  static iree_status_t Ctl(void* self, iree_vm_loop_command_t command,
                           const void* params, void** inout_ptr) {
    auto* loop = static_cast<CooperativeLoop*>(self);
    Item item;
    switch (command) {
      case IREE_VM_LOOP_COMMAND_CALL:
        item.callback =
            static_cast<const iree_vm_loop_call_params_t*>(params)->callback;
        break;
      case IREE_VM_LOOP_COMMAND_WAIT_UNTIL: {
        auto* wait =
            static_cast<const iree_vm_loop_wait_until_params_t*>(params);
        item.callback = wait->callback;
        item.waits.push_back(iree_wait_source_delay(wait->deadline_ns));
        break;
      }
      case IREE_VM_LOOP_COMMAND_WAIT_ONE: {
        auto* wait = static_cast<const iree_vm_loop_wait_one_params_t*>(params);
        item.callback = wait->callback;
        item.deadline_ns = wait->deadline_ns;
        item.waits.push_back(wait->wait_source);
        break;
      }
      case IREE_VM_LOOP_COMMAND_WAIT_ANY:
      case IREE_VM_LOOP_COMMAND_WAIT_ALL: {
        auto* wait =
            static_cast<const iree_vm_loop_wait_multi_params_t*>(params);
        item.callback = wait->callback;
        item.deadline_ns = wait->deadline_ns;
        item.any = command == IREE_VM_LOOP_COMMAND_WAIT_ANY;
        item.waits.assign(wait->wait_sources, wait->wait_sources + wait->count);
        break;
      }
      default:
        return iree_make_status(IREE_STATUS_UNIMPLEMENTED, "loop command %u",
                                command);
    }
    if (!item.waits.empty()) ++loop->wait_count_;
    loop->items_.push_back(std::move(item));
    return iree_ok_status();
  }

  std::deque<Item> items_;
  size_t wait_count_ = 0;
};

// One rank's asynchronous invocation and its result.
struct CooperativeCall {
  iree_vm_async_invoke_state_t state;
  iree_status_t status = iree_ok_status();
  iree_vm_list_t* outputs = nullptr;
  bool done = false;
};

static iree_status_t OnCooperativeCall(void* user_data, iree_vm_loop_t loop,
                                       iree_status_t status,
                                       iree_vm_list_t* outputs) {
  auto* call = static_cast<CooperativeCall*>(user_data);
  call->status = status;
  call->outputs = outputs;
  call->done = true;
  return iree_ok_status();
}

// Starts cooperative.run on |rank| in |loop|; |signal| is reached once the
// gather completes on the device.
bool StartCooperativeRun(Harness& harness, CooperativeLoop& loop, int rank,
                         const std::vector<int32_t>& input,
                         iree_hal_fence_t* signal, CooperativeCall* call) {
  iree_runtime_session_t* session = harness.ranks[rank].session;
  iree_vm_function_t function;
  iree_vm_list_t* arguments = nullptr;
  iree_vm_list_t* outputs = nullptr;
  iree_hal_buffer_view_t* view = harness.Input(rank, input);
  bool ok = view &&
            Check(iree_runtime_session_lookup_function(
                      session, IREE_SV("cooperative.run"), &function),
                  "lookup") &&
            Check(iree_vm_list_create(iree_vm_make_undefined_type_def(), 3,
                                      iree_allocator_system(), &arguments),
                  "arguments") &&
            Check(iree_vm_list_create(iree_vm_make_undefined_type_def(), 1,
                                      iree_allocator_system(), &outputs),
                  "outputs");
  if (ok) {
    iree_vm_ref_t ref = iree_hal_buffer_view_retain_ref(view);
    iree_vm_ref_t wait_ref = iree_vm_ref_null();
    iree_vm_ref_t signal_ref = iree_hal_fence_retain_ref(signal);
    ok = Check(iree_vm_list_push_ref_move(arguments, &ref), "push") &&
         Check(iree_vm_list_push_ref_move(arguments, &wait_ref), "push wait") &&
         Check(iree_vm_list_push_ref_move(arguments, &signal_ref),
               "push signal");
    iree_vm_ref_release(&ref);
    iree_vm_ref_release(&signal_ref);
  }
  ok = ok &&
       Check(iree_vm_async_invoke(
                 loop.loop(), &call->state,
                 iree_runtime_session_context(session), function,
                 IREE_VM_INVOCATION_FLAG_NONE, /*policy=*/nullptr, arguments,
                 outputs, iree_allocator_system(), OnCooperativeCall, call),
             "async invoke");
  iree_vm_list_release(arguments);
  iree_vm_list_release(outputs);
  if (view) iree_hal_buffer_view_release(view);
  return ok;
}

// Both ranks call cooperative.run on one host loop. Rank 0's split yields
// until rank 1 posts, so neither blocks the thread the other needs, and the
// reversed group puts rank 1's rows first. The gathers complete on the
// devices after the loop drains.
bool CooperativeSplitOnOneLoop(Harness& harness) {
  const std::array<std::vector<int32_t>, kRankCount> inputs = {{
      {1, 2, 3, 4, 5, 6},
      {10, 20, 30, 40, 50, 60},
  }};
  CooperativeLoop loop;
  std::array<CooperativeCall, kRankCount> calls;
  std::array<iree_hal_fence_t*, kRankCount> gathered_fences = {};
  bool ok = true;
  for (int r = 0; r < kRankCount && ok; ++r) {
    gathered_fences[r] = NewFence(harness, r);
    ok = gathered_fences[r] &&
         StartCooperativeRun(harness, loop, r, inputs[r], gathered_fences[r],
                             &calls[r]);
  }
  ok = ok &&
       Check(loop.Run(iree_time_now() + 10ll * 1000 * 1000 * 1000), "loop");
  const std::vector<int32_t> expected = {10, 20, 30, 40, 50, 60,
                                         1,  2,  3,  4,  5,  6};
  for (int r = 0; r < kRankCount; ++r) {
    std::vector<int32_t> gathered;
    bool callOk = Check(calls[r].status, "cooperative call");
    bool passed = ok && calls[r].done && callOk &&
                  WaitFence(gathered_fences[r], "cooperative gather");
    calls[r].status = iree_ok_status();
    iree_vm_ref_t ref = iree_vm_ref_null();
    passed = passed &&
             Check(iree_vm_list_get_ref_assign(calls[r].outputs, 0, &ref),
                   "output") &&
             harness.ReadI32(r, iree_hal_buffer_view_deref(ref), &gathered) &&
             gathered == expected;
    if (!passed) {
      Print("gathered", r, gathered);
      ok = false;
    }
    iree_status_ignore(calls[r].status);
    iree_vm_list_release(calls[r].outputs);
    if (gathered_fences[r]) iree_hal_fence_release(gathered_fences[r]);
  }
  std::printf("CooperativeSplitOnOneLoop %s\n", ok ? "PASS" : "FAIL");
  return ok;
}

// A host that asks for a synchronous HAL module gets a split that blocks
// inline: rank 0's loop never waits, while rank 1 posts from its own thread.
bool SynchronousModuleSplitsInline(Harness& harness) {
  const std::array<std::vector<int32_t>, kRankCount> inputs = {{
      {1, 2, 3, 4, 5, 6},
      {10, 20, 30, 40, 50, 60},
  }};
  const auto* toc = iree_tests_e2e_native_bindings_cooperative_split_create();
  iree_allocator_t host = iree_allocator_system();
  iree_vm_module_t* hal_module = nullptr;
  iree_vm_module_t* module = nullptr;
  iree_vm_context_t* context = nullptr;
  bool ok =
      Check(iree_hal_module_create_with_devices(
                harness.vm_instance(), iree_hal_module_device_policy_default(),
                1, &harness.ranks[0].device, IREE_HAL_MODULE_FLAG_SYNCHRONOUS,
                iree_hal_module_debug_sink_null(), host, &hal_module),
            "hal module") &&
      Check(iree_vm_bytecode_module_create(
                harness.vm_instance(), IREE_VM_BYTECODE_MODULE_FLAG_NONE,
                iree_make_const_byte_span(toc->data, toc->size),
                iree_allocator_null(), host, &module),
            "bytecode module");
  if (ok) {
    std::array<iree_vm_module_t*, 2> modules = {hal_module, module};
    ok = Check(iree_vm_context_create_with_modules(
                   harness.vm_instance(), IREE_VM_CONTEXT_FLAG_NONE,
                   modules.size(), modules.data(), host, &context),
               "context");
  }
  std::array<iree_hal_fence_t*, kRankCount> gathered_fences = {
      NewFence(harness, 0), NewFence(harness, 1)};
  ok = ok && gathered_fences[0] && gathered_fences[1];
  std::vector<int32_t> peer_gathered;
  bool peer_ok = false;
  std::thread peer;
  if (ok) {
    peer = std::thread([&] {
      iree_runtime_call_t call = {};
      peer_ok = CallAsync(harness, 1, "cooperative.run", inputs[1],
                          /*wait=*/nullptr, gathered_fences[1], &call) &&
                WaitFence(gathered_fences[1], "peer gather") &&
                ReadAsyncOutput(harness, 1, &call, &peer_gathered);
      iree_runtime_call_deinitialize(&call);
    });
  }
  CooperativeLoop loop;
  CooperativeCall call;
  iree_vm_function_t function;
  iree_vm_list_t* arguments = nullptr;
  iree_vm_list_t* outputs = nullptr;
  iree_hal_buffer_view_t* view = ok ? harness.Input(0, inputs[0]) : nullptr;
  ok = ok && view &&
       Check(iree_vm_module_lookup_function_by_name(
                 module, IREE_VM_FUNCTION_LINKAGE_EXPORT, IREE_SV("run"),
                 &function),
             "lookup") &&
       Check(iree_vm_list_create(iree_vm_make_undefined_type_def(), 3, host,
                                 &arguments),
             "arguments") &&
       Check(iree_vm_list_create(iree_vm_make_undefined_type_def(), 1, host,
                                 &outputs),
             "outputs");
  if (ok) {
    iree_vm_ref_t ref = iree_hal_buffer_view_retain_ref(view);
    iree_vm_ref_t wait_ref = iree_vm_ref_null();
    iree_vm_ref_t signal_ref = iree_hal_fence_retain_ref(gathered_fences[0]);
    ok = Check(iree_vm_list_push_ref_move(arguments, &ref), "push") &&
         Check(iree_vm_list_push_ref_move(arguments, &wait_ref), "push wait") &&
         Check(iree_vm_list_push_ref_move(arguments, &signal_ref),
               "push signal") &&
         Check(iree_vm_async_invoke(loop.loop(), &call.state, context, function,
                                    IREE_VM_INVOCATION_FLAG_NONE,
                                    /*policy=*/nullptr, arguments, outputs,
                                    host, OnCooperativeCall, &call),
               "async invoke");
    iree_vm_ref_release(&ref);
    iree_vm_ref_release(&signal_ref);
  }
  ok = ok &&
       Check(loop.Run(iree_time_now() + 10ll * 1000 * 1000 * 1000), "loop");
  if (peer.joinable()) peer.join();
  std::vector<int32_t> gathered;
  iree_vm_ref_t ref = iree_vm_ref_null();
  bool callOk = Check(call.status, "synchronous call");
  ok = ok && call.done && callOk && WaitFence(gathered_fences[0], "gather") &&
       Check(iree_vm_list_get_ref_assign(call.outputs, 0, &ref), "output") &&
       harness.ReadI32(0, iree_hal_buffer_view_deref(ref), &gathered);
  call.status = iree_ok_status();
  const std::vector<int32_t> expected = {10, 20, 30, 40, 50, 60,
                                         1,  2,  3,  4,  5,  6};
  ok = ok && peer_ok && loop.wait_count() == 0 && gathered == expected &&
       peer_gathered == expected;
  if (!ok) {
    std::fprintf(stderr, "  loop waits: %zu\n", loop.wait_count());
    Print("gathered", 0, gathered);
    Print("gathered", 1, peer_gathered);
  }
  iree_status_ignore(call.status);
  iree_vm_list_release(call.outputs);
  iree_vm_list_release(arguments);
  iree_vm_list_release(outputs);
  if (view) iree_hal_buffer_view_release(view);
  for (iree_hal_fence_t* fence : gathered_fences) {
    if (fence) iree_hal_fence_release(fence);
  }
  iree_vm_context_release(context);
  iree_vm_module_release(module);
  iree_vm_module_release(hal_module);
  std::printf("SynchronousModuleSplitsInline %s\n", ok ? "PASS" : "FAIL");
  return ok;
}

// Rank 0 splits alone and the loop's deadline passes: the call fails with the
// status of its wait.
bool CooperativeSplitTimesOut(Harness& harness) {
  CooperativeLoop loop;
  CooperativeCall call;
  iree_hal_fence_t* gathered = NewFence(harness, 0);
  bool ok = gathered &&
            StartCooperativeRun(harness, loop, 0, {1, 2, 3, 4, 5, 6}, gathered,
                                &call) &&
            Check(loop.Run(iree_time_now() + 100ll * 1000 * 1000), "loop") &&
            call.done;
  const iree_status_code_t code = iree_status_code(call.status);
  ok = ok && code == IREE_STATUS_DEADLINE_EXCEEDED;
  if (!ok) {
    std::fprintf(stderr, "  status: %s\n", iree_status_code_string(code));
  }
  iree_status_free(call.status);
  iree_vm_list_release(call.outputs);
  if (gathered) iree_hal_fence_release(gathered);
  std::printf("CooperativeSplitTimesOut %s\n", ok ? "PASS" : "FAIL");
  return ok;
}

}  // namespace

int main() {
  bool ok = true;
  {
    Harness harness;
    ok = harness.Create() && TwoRankAllGatherAndSum(harness) &&
         DynamicSubtractAllReduce(harness) &&
         DynamicShapeCollectives(harness) && TypedCollectives(harness) &&
         RootedCollectives(harness) && QuantizedReductions(harness) &&
         GlobalIdReduce(harness) && SharedWorkerAsyncProgress(harness) &&
         DeviceSendRecvTokens(harness) && EmptyTransfer(harness) &&
         CheckedReducers(harness) && CooperativeSplitOnOneLoop(harness) &&
         SynchronousModuleSplitsInline(harness);
    harness.Destroy();
  }
  // An aborted participant cannot rejoin its world: one harness per case.
  for (bool (*run_case)(Harness&) :
       {AbortWaitingPeer, FailedWaitFailsPeer, TeardownWithWaitingPeer,
        TransferFailure, LateReceiver, OutsideEveryGroup,
        FailedReducerAssertion, CooperativeSplitTimesOut}) {
    Harness harness;
    ok = harness.Create() && run_case(harness) && ok;
    harness.Destroy();
  }
  return ok ? 0 : 1;
}
