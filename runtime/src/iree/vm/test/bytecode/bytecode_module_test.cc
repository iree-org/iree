// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <array>
#include <cstring>
#include <string>

#include "iree/base/api.h"
#include "iree/vm/api.h"
#include "iree/vm/bytecode/module.h"
#include "iree/vm/bytecode/utils/features.h"
#include "iree/vm/test/all_bytecode_modules.h"
#include "iree/vm/test/async_caller_ops_c.h"
#include "iree/vm/testing/test_runner.h"
#include "iree/vm/testing/yieldable_test_module.h"

IREE_VM_TEST_RUNNER_STATIC_STORAGE();

namespace iree::vm::testing {
namespace {

std::vector<VMTestParams> GetBytecodeTestParams() {
  std::vector<VMTestParams> test_params;

  // Prerequisite factory for modules that import from yieldable_test.
  auto yieldable_test_factory = [](iree_vm_instance_t* inst,
                                   iree_vm_module_t** out_mod) {
    return yieldable_test_module_create(inst, iree_allocator_system(), out_mod);
  };

  iree_vm_instance_t* instance = nullptr;
  IREE_CHECK_OK(iree_vm_instance_create(IREE_VM_TYPE_CAPACITY_DEFAULT,
                                        iree_allocator_system(), &instance));

  const struct iree_file_toc_t* module_file_toc =
      all_bytecode_modules_c_create();
  const iree_vm_FeatureBits_enum_t available_features =
      iree_vm_bytecode_available_features();
  for (size_t i = 0; i < all_bytecode_modules_c_size(); ++i) {
    const auto& module_file = module_file_toc[i];
    std::string module_name(module_file.name);
    iree_const_byte_span_t module_data = iree_const_byte_span_t{
        reinterpret_cast<const uint8_t*>(module_file.data),
        static_cast<iree_host_size_t>(module_file.size)};

    iree_vm_FeatureBits_enum_t required_features = 0;
    IREE_CHECK_OK(iree_vm_bytecode_module_query_required_features(
        module_data, &required_features));
    if (!iree_all_bits_set(available_features, required_features)) {
      continue;
    }

    iree_vm_module_t* module = nullptr;
    IREE_CHECK_OK(iree_vm_bytecode_module_create(
        instance, IREE_VM_BYTECODE_MODULE_FLAG_NONE, module_data,
        iree_allocator_null(), iree_allocator_system(), &module));

    iree_vm_module_signature_t signature = iree_vm_module_signature(module);
    for (iree_host_size_t j = 0; j < signature.export_function_count; ++j) {
      iree_vm_function_t function;
      IREE_CHECK_OK(iree_vm_module_lookup_function_by_ordinal(
          module, IREE_VM_FUNCTION_LINKAGE_EXPORT, j, &function));
      iree_string_view_t function_name = iree_vm_function_name(&function);
      std::string fn_name(function_name.data, function_name.size);

      // Capture module data for lambda.
      const void* data = module_file.data;
      iree_host_size_t size = module_file.size;

      std::vector<VMModuleCreateFn> prereqs;
      prereqs.push_back(yieldable_test_factory);

      test_params.push_back({
          module_name,
          fn_name,
          [data, size](iree_vm_instance_t* inst, iree_vm_module_t** out_mod) {
            return iree_vm_bytecode_module_create(
                inst, IREE_VM_BYTECODE_MODULE_FLAG_NONE,
                iree_const_byte_span_t{reinterpret_cast<const uint8_t*>(data),
                                       static_cast<iree_host_size_t>(size)},
                iree_allocator_null(), iree_allocator_system(), out_mod);
          },
          /*expects_failure=*/fn_name.find("fail_") == 0,
          /*prerequisite_modules=*/prereqs,
      });
    }
    iree_vm_module_release(module);
  }

  iree_vm_instance_release(instance);
  return test_params;
}

class VMBytecodeTest : public VMTestRunner<> {};

IREE_VM_TEST_F(VMBytecodeTest)

INSTANTIATE_TEST_SUITE_P(bytecode, VMBytecodeTest,
                         ::testing::ValuesIn(GetBytecodeTestParams()),
                         ::testing::PrintToStringParamName());

// Invokes |function_name| of async_ops, or of async_caller_ops when
// |through_caller|, with iree_vm_invoke, which resumes through
// iree_vm_resume_invoke.
iree_status_t InvokeAsyncOp(const char* function_name,
                            bool through_caller = false) {
  const struct iree_file_toc_t* module_file_toc =
      all_bytecode_modules_c_create();
  const struct iree_file_toc_t* async_ops = nullptr;
  for (size_t i = 0; i < all_bytecode_modules_c_size(); ++i) {
    if (std::strcmp(module_file_toc[i].name, "async_ops.vmfb") == 0) {
      async_ops = &module_file_toc[i];
    }
  }
  if (!async_ops) {
    return iree_make_status(IREE_STATUS_NOT_FOUND, "async_ops.vmfb");
  }
  iree_vm_instance_t* instance = nullptr;
  IREE_RETURN_IF_ERROR(iree_vm_instance_create(
      IREE_VM_TYPE_CAPACITY_DEFAULT, iree_allocator_system(), &instance));
  iree_vm_module_t* yieldable = nullptr;
  iree_vm_module_t* module = nullptr;
  iree_vm_module_t* caller = nullptr;
  iree_vm_context_t* context = nullptr;
  iree_status_t status = yieldable_test_module_create(
      instance, iree_allocator_system(), &yieldable);
  if (iree_status_is_ok(status)) {
    status = iree_vm_bytecode_module_create(
        instance, IREE_VM_BYTECODE_MODULE_FLAG_NONE,
        iree_const_byte_span_t{
            reinterpret_cast<const uint8_t*>(async_ops->data),
            static_cast<iree_host_size_t>(async_ops->size)},
        iree_allocator_null(), iree_allocator_system(), &module);
  }
  if (iree_status_is_ok(status) && through_caller) {
    const struct iree_file_toc_t* caller_file = async_caller_ops_c_create();
    status = iree_vm_bytecode_module_create(
        instance, IREE_VM_BYTECODE_MODULE_FLAG_NONE,
        iree_const_byte_span_t{
            reinterpret_cast<const uint8_t*>(caller_file->data),
            static_cast<iree_host_size_t>(caller_file->size)},
        iree_allocator_null(), iree_allocator_system(), &caller);
  }
  if (iree_status_is_ok(status)) {
    std::array<iree_vm_module_t*, 3> modules = {yieldable, module, caller};
    status = iree_vm_context_create_with_modules(
        instance, IREE_VM_CONTEXT_FLAG_NONE, caller ? 3 : 2, modules.data(),
        iree_allocator_system(), &context);
  }
  iree_vm_function_t function;
  if (iree_status_is_ok(status)) {
    status = iree_vm_module_lookup_function_by_name(
        caller ? caller : module, IREE_VM_FUNCTION_LINKAGE_EXPORT,
        iree_make_cstring_view(function_name), &function);
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_invoke(context, function, IREE_VM_INVOCATION_FLAG_NONE,
                            /*policy=*/nullptr, /*inputs=*/nullptr,
                            /*outputs=*/nullptr, iree_allocator_system());
  }
  iree_vm_context_release(context);
  iree_vm_module_release(caller);
  iree_vm_module_release(module);
  iree_vm_module_release(yieldable);
  iree_vm_instance_release(instance);
  return status;
}

// The import's bytecode caller re-enters it after the wait.
TEST(VMBytecodeInvokeTest, ResumesWaitingImport) {
  IREE_EXPECT_OK(InvokeAsyncOp("test_call_yieldable_import_waits"));
}

// A wait two bytecode frames down resumes through the outer caller, which
// re-enters the inner function with its own result buffer.
TEST(VMBytecodeInvokeTest, ResumesWaitThroughBytecodeImport) {
  IREE_EXPECT_OK(InvokeAsyncOp("test_call_yieldable_bytecode_import_waits",
                               /*through_caller=*/true));
}

// A yielding import reached by a plain call fails rather than resuming past
// its frame.
TEST(VMBytecodeInvokeTest, PlainCallToYieldingImportFails) {
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        InvokeAsyncOp("fail_plain_call_to_yielding_import"));
}

// Yields without a wait frame resume at once.
TEST(VMBytecodeInvokeTest, ResumesYields) {
  IREE_EXPECT_OK(InvokeAsyncOp("test_yield_sequence"));
  IREE_EXPECT_OK(InvokeAsyncOp("test_call_yieldable_import_yields_3"));
}

}  // namespace
}  // namespace iree::vm::testing
