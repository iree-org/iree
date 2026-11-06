// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "iree/base/api.h"
#include "iree/base/status_cc.h"
#include "iree/hal/api.h"
#include "iree/hal/command_buffer.h"
#include "iree/modules/hal/types.h"
#include "iree/runtime/api.h"
#include "iree/vm/native_module_cc.h"
#include "tests/e2e/native_bindings/result_dims_module_c.h"

namespace {

int callback_count = 0;

iree::Status FillBuffer(iree_hal_command_buffer_t* command_buffer,
                        iree_hal_buffer_t* buffer, int64_t offset,
                        int64_t length, uint32_t pattern) {
  const auto target = iree_hal_make_buffer_ref(buffer, offset, length);
  return iree_hal_command_buffer_fill_buffer(command_buffer, target, &pattern,
                                             sizeof(pattern),
                                             IREE_HAL_FILL_FLAG_NONE);
}

struct State {
  iree::Status ResultDims(iree_hal_command_buffer_t* command_buffer,
                          int64_t prefix_ordinal,
                          iree_hal_buffer_t* prefix_buffer,
                          int64_t prefix_offset, int64_t prefix_length,
                          int64_t a_ordinal, iree_hal_buffer_t* a_buffer,
                          int64_t a_offset, int64_t a_length, int64_t b_ordinal,
                          iree_hal_buffer_t* b_buffer, int64_t b_offset,
                          int64_t b_length, int64_t c_ordinal,
                          iree_hal_buffer_t* c_buffer, int64_t c_offset,
                          int64_t c_length) {
    ++callback_count;
    if (prefix_length != 4 || a_length != 12 || b_length != 40 ||
        c_length != 4) {
      return iree::Status(iree::StatusCode::kFailedPrecondition,
                          "unexpected native binding lengths");
    }
    (void)prefix_ordinal;
    (void)prefix_buffer;
    (void)prefix_offset;
    (void)a_ordinal;
    (void)b_ordinal;
    (void)c_ordinal;
    auto status =
        FillBuffer(command_buffer, a_buffer, a_offset, a_length, 0x42240000u);
    if (!status.ok()) return status;
    status =
        FillBuffer(command_buffer, b_buffer, b_offset, b_length, 0x42280000u);
    if (!status.ok()) return status;
    return FillBuffer(command_buffer, c_buffer, c_offset, c_length,
                      0x2a2a2a2au);
  }
};

const iree::vm::NativeFunction<State> kFunctions[] = {
    iree::vm::MakeNativeFunction("result_dims", &State::ResultDims),
};

class NativeModule final : public iree::vm::NativeModule<State> {
 public:
  using iree::vm::NativeModule<State>::NativeModule;

 protected:
  iree::StatusOr<std::unique_ptr<State>> CreateState(
      iree_allocator_t) override {
    return std::make_unique<State>();
  }
  iree::StatusOr<std::unique_ptr<State>> ForkState(State*,
                                                   iree_allocator_t) override {
    return CreateState(iree_allocator_system());
  }
};

bool Check(iree_status_t status, const char* label) {
  if (iree_status_is_ok(status)) return true;
  std::fprintf(stderr, "%s: ", label);
  iree_status_fprint(stderr, status);
  iree_status_free(status);
  return false;
}

iree_hal_buffer_view_t* CreateView(iree_hal_device_t* device, size_t rank,
                                   const iree_hal_dim_t* shape,
                                   iree_hal_element_type_t element_type,
                                   const void* data, size_t data_length) {
  iree_hal_buffer_view_t* view = nullptr;
  iree_hal_buffer_params_t params = {};
  params.usage = IREE_HAL_BUFFER_USAGE_DEFAULT;
  params.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
  if (!Check(iree_hal_buffer_view_allocate_buffer_copy(
                 device, iree_hal_device_allocator(device), rank, shape,
                 element_type, IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, params,
                 iree_make_const_byte_span(data, data_length), &view),
             "allocate input")) {
    return nullptr;
  }
  return view;
}

bool ReadView(iree_hal_device_t* device, iree_hal_buffer_view_t* view,
              void* data, size_t data_length) {
  return Check(
      iree_hal_device_transfer_d2h(
          device, iree_hal_buffer_view_buffer(view), 0, data, data_length,
          IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT, iree_infinite_timeout()),
      "read output");
}

bool HasShape(iree_hal_buffer_view_t* view,
              std::initializer_list<int64_t> expected) {
  if (iree_hal_buffer_view_shape_rank(view) != expected.size()) return false;
  std::vector<iree_hal_dim_t> shape(expected.size());
  if (!Check(
          iree_hal_buffer_view_shape(view, shape.size(), shape.data(), nullptr),
          "read output shape")) {
    return false;
  }
  return std::equal(shape.begin(), shape.end(), expected.begin(),
                    expected.end());
}

bool Run(const iree_const_byte_span_t module_data) {
  iree_runtime_instance_options_t instance_options;
  iree_runtime_instance_options_initialize(&instance_options);
  iree_runtime_instance_options_use_all_available_drivers(&instance_options);
  iree_runtime_instance_t* instance = nullptr;
  if (!Check(iree_runtime_instance_create(&instance_options,
                                          iree_allocator_system(), &instance),
             "create runtime instance")) {
    return false;
  }

  iree_hal_device_t* device = nullptr;
  bool ok = Check(iree_runtime_instance_try_create_default_device(
                      instance, iree_make_cstring_view("local-task"), &device),
                  "create local-task device");
  iree_runtime_session_options_t session_options;
  iree_runtime_session_options_initialize(&session_options);
  iree_runtime_session_t* session = nullptr;
  if (ok) {
    ok = Check(iree_runtime_session_create_with_device(
                   instance, &session_options, device,
                   iree_runtime_instance_host_allocator(instance), &session),
               "create session");
  }
  if (ok) {
    auto module = std::make_unique<NativeModule>(
        "native_alias", 0, iree_runtime_instance_vm_instance(instance),
        iree_runtime_session_host_allocator(session),
        iree::span<const iree::vm::NativeFunction<State>>(kFunctions));
    auto* module_interface = module->interface();
    ok = Check(iree_runtime_session_append_module(session, module_interface),
               "append native module");
    if (ok) {
      iree_vm_module_release(module_interface);
      module.release();
    }
  }
  if (ok) {
    ok = Check(iree_runtime_session_append_bytecode_module_from_memory(
                   session, module_data, iree_allocator_null()),
               "append bytecode module");
  }

  const int32_t prefix[] = {0};
  const std::array<float, 3> input_a = {1.0f, 2.0f, 3.0f};
  const std::array<float, 10> input_b = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f,
                                         5.0f, 6.0f, 7.0f, 8.0f, 9.0f};
  const std::array<int8_t, 4> input_c = {1, 2, 3, 4};
  const iree_hal_dim_t shape_prefix[] = {1};
  const iree_hal_dim_t shape_a[] = {3};
  const iree_hal_dim_t shape_b[] = {2, 5};
  const iree_hal_dim_t shape_c[] = {4};
  std::array<iree_hal_buffer_view_t*, 4> inputs = {};
  if (ok) {
    inputs = {
        CreateView(device, 1, shape_prefix, IREE_HAL_ELEMENT_TYPE_SINT_32,
                   prefix, sizeof(prefix)),
        CreateView(device, 1, shape_a, IREE_HAL_ELEMENT_TYPE_FLOAT_32,
                   input_a.data(), sizeof(input_a)),
        CreateView(device, 2, shape_b, IREE_HAL_ELEMENT_TYPE_FLOAT_32,
                   input_b.data(), sizeof(input_b)),
        CreateView(device, 1, shape_c, IREE_HAL_ELEMENT_TYPE_SINT_8,
                   input_c.data(), sizeof(input_c)),
    };
  }
  for (auto* input : inputs) ok &= input != nullptr;

  iree_runtime_call_t call = {};
  if (ok) {
    ok = Check(iree_runtime_call_initialize_by_name(
                   session, iree_make_cstring_view("module.run"), &call),
               "initialize call");
  }
  for (auto* input : inputs) {
    if (ok) {
      ok = Check(iree_runtime_call_inputs_push_back_buffer_view(&call, input),
                 "push input");
    }
  }
  if (ok) ok = Check(iree_runtime_call_invoke(&call, 0), "invoke run");

  std::array<iree_hal_buffer_view_t*, 6> outputs = {};
  for (auto& output : outputs) {
    if (ok) {
      ok =
          Check(iree_runtime_call_outputs_pop_front_buffer_view(&call, &output),
                "pop output");
    }
  }

  std::array<float, 3> original_a = {};
  std::array<float, 3> mutated_a = {};
  std::array<float, 10> original_b = {};
  std::array<float, 10> mutated_b = {};
  std::array<int8_t, 4> original_c = {};
  std::array<int8_t, 4> mutated_c = {};
  if (ok) {
    ok = ReadView(device, outputs[0], original_a.data(), sizeof(original_a)) &&
         ReadView(device, outputs[1], mutated_a.data(), sizeof(mutated_a)) &&
         ReadView(device, outputs[2], original_b.data(), sizeof(original_b)) &&
         ReadView(device, outputs[3], mutated_b.data(), sizeof(mutated_b)) &&
         ReadView(device, outputs[4], original_c.data(), sizeof(original_c)) &&
         ReadView(device, outputs[5], mutated_c.data(), sizeof(mutated_c));
  }

  std::array<float, 3> caller_a = {};
  std::array<float, 10> caller_b = {};
  std::array<int8_t, 4> caller_c = {};
  if (ok) {
    ok = ReadView(device, inputs[1], caller_a.data(), sizeof(caller_a)) &&
         ReadView(device, inputs[2], caller_b.data(), sizeof(caller_b)) &&
         ReadView(device, inputs[3], caller_c.data(), sizeof(caller_c));
  }

  const std::array<float, 3> expected_mutated_a = {41.0f, 41.0f, 41.0f};
  const std::array<float, 10> expected_mutated_b = {
      42.0f, 42.0f, 42.0f, 42.0f, 42.0f, 42.0f, 42.0f, 42.0f, 42.0f, 42.0f};
  const std::array<int8_t, 4> expected_mutated_c = {42, 42, 42, 42};
  const bool shapes =
      ok && HasShape(outputs[0], {3}) && HasShape(outputs[1], {3}) &&
      HasShape(outputs[2], {2, 5}) && HasShape(outputs[3], {2, 5}) &&
      HasShape(outputs[4], {4}) && HasShape(outputs[5], {4});
  const bool passed =
      shapes && original_a == input_a && mutated_a == expected_mutated_a &&
      original_b == input_b && mutated_b == expected_mutated_b &&
      original_c == input_c && mutated_c == expected_mutated_c &&
      caller_a == input_a && caller_b == input_b && caller_c == input_c &&
      callback_count == 1;
  std::printf("result_dims: output shapes [3], [2,5], [4], callback=%d %s\n",
              callback_count, passed ? "PASS" : "FAIL");

  for (auto* output : outputs) {
    if (output) iree_hal_buffer_view_release(output);
  }
  iree_runtime_call_deinitialize(&call);
  for (auto* input : inputs) {
    if (input) iree_hal_buffer_view_release(input);
  }
  if (session) iree_runtime_session_release(session);
  if (device) iree_hal_device_release(device);
  iree_runtime_instance_release(instance);
  return passed;
}

}  // namespace

int main() {
  const auto* module_toc = iree_tests_e2e_native_bindings_result_dims_create();
  const auto module_data =
      iree_make_const_byte_span(module_toc->data, module_toc->size);
  return Run(module_data) ? 0 : 1;
}
