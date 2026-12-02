// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-convert-to-spirv)' %s | FileCheck %s

// Without Int8, i8 values are held in the low bits of i32 words. Operations
// whose result depends on the high bits first extend their operands by
// signedness: signed ones sign-extend from bit 7.

module attributes {spirv.target_env = #spirv.target_env<#spirv.vce<v1.0, [Shader], []>, #spirv.resource_limits<>>} {
  // CHECK-LABEL: spirv.func @narrow_divsi
  //  CHECK-SAME:   (%[[A:.+]]: i32, %[[B:.+]]: i32)
  //       CHECK:   %[[A_SHL:.+]] = spirv.ShiftLeftLogical %[[A]], %{{.+}}
  //       CHECK:   %[[A_EXT:.+]] = spirv.ShiftRightArithmetic %[[A_SHL]], %{{.+}}
  //       CHECK:   %[[B_SHL:.+]] = spirv.ShiftLeftLogical %[[B]], %{{.+}}
  //       CHECK:   %[[B_EXT:.+]] = spirv.ShiftRightArithmetic %[[B_SHL]], %{{.+}}
  //       CHECK:   %[[DIV:.+]] = spirv.SDiv %[[A_EXT]], %[[B_EXT]] : i32
  //       CHECK:   %[[LOW:.+]] = spirv.BitwiseAnd %[[DIV]], %{{.+}} : i32
  //       CHECK:   spirv.ReturnValue %[[LOW]]
  func.func @narrow_divsi(%a: i8, %b: i8) -> i8 {
    %0 = arith.divsi %a, %b : i8
    return %0 : i8
  }
}

// -----

// A signed comparison compares sign-extended operands.
module attributes {spirv.target_env = #spirv.target_env<#spirv.vce<v1.0, [Shader], []>, #spirv.resource_limits<>>} {
  // CHECK-LABEL: spirv.func @narrow_cmpi_slt
  //  CHECK-SAME:   (%[[A:.+]]: i32, %[[B:.+]]: i32)
  //       CHECK:   %[[A_SHL:.+]] = spirv.ShiftLeftLogical %[[A]], %{{.+}}
  //       CHECK:   %[[A_EXT:.+]] = spirv.ShiftRightArithmetic %[[A_SHL]], %{{.+}}
  //       CHECK:   %[[B_SHL:.+]] = spirv.ShiftLeftLogical %[[B]], %{{.+}}
  //       CHECK:   %[[B_EXT:.+]] = spirv.ShiftRightArithmetic %[[B_SHL]], %{{.+}}
  //       CHECK:   %[[LT:.+]] = spirv.SLessThan %[[A_EXT]], %[[B_EXT]] : i32
  //       CHECK:   spirv.ReturnValue %[[LT]]
  func.func @narrow_cmpi_slt(%a: i8, %b: i8) -> i1 {
    %0 = arith.cmpi slt, %a, %b : i8
    return %0 : i1
  }
}

// -----

// An unsigned division masks its operands to their logical bits.
module attributes {spirv.target_env = #spirv.target_env<#spirv.vce<v1.0, [Shader], []>, #spirv.resource_limits<>>} {
  // CHECK-LABEL: spirv.func @narrow_divui
  //  CHECK-SAME:   (%[[A:.+]]: i32, %[[B:.+]]: i32)
  //       CHECK:   %[[A_EXT:.+]] = spirv.BitwiseAnd %[[A]], %{{.+}} : i32
  //       CHECK:   %[[B_EXT:.+]] = spirv.BitwiseAnd %[[B]], %{{.+}} : i32
  //       CHECK:   %[[DIV:.+]] = spirv.UDiv %[[A_EXT]], %[[B_EXT]] : i32
  //       CHECK:   %[[LOW:.+]] = spirv.BitwiseAnd %[[DIV]], %{{.+}} : i32
  //       CHECK:   spirv.ReturnValue %[[LOW]]
  func.func @narrow_divui(%a: i8, %b: i8) -> i8 {
    %0 = arith.divui %a, %b : i8
    return %0 : i8
  }
}

// -----

// An emulated i4 sign-extended into native i8 must discard the packed high nibble.
#layout = #hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer>]>
hal.executable private @subbyte_to_native_i8 {
  hal.executable.variant @vulkan target(<"vulkan-spirv", "vulkan-spirv-fb">) {
    hal.executable.export public @subbyte_to_native_i8 layout(#layout) <workgroup_size = [1: index, 1: index, 1: index]>
    builtin.module attributes {spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader, Int8, StorageBuffer8BitAccess], [SPV_KHR_8bit_storage]>, #spirv.resource_limits<>>} {
      // CHECK-LABEL: spirv.func @subbyte_to_native_i8()
      // CHECK: %[[LEFT:.+]] = spirv.ShiftLeftLogical %{{.+}}, %{{.+}} : i32, i32
      // CHECK: %[[SIGNED:.+]] = spirv.ShiftRightArithmetic %[[LEFT]], %{{.+}} : i32, i32
      // CHECK: spirv.{{[SU]}}Convert %[[SIGNED]] : i32 to i8
      func.func @subbyte_to_native_i8() {
        %value = hal.interface.constant.load layout(#layout) ordinal(0) : i32
        %narrow = arith.trunci %value : i32 to i4
        %extended = arith.extsi %narrow : i4 to i8
        %out = hal.interface.binding.subspan layout(#layout) binding(0) : memref<4xi8, #spirv.storage_class<StorageBuffer>>
        %zero = arith.constant 0 : index
        memref.store %extended, %out[%zero] : memref<4xi8, #spirv.storage_class<StorageBuffer>>
        return
      }
    }
  }
}

// -----

// An i4 addition may leave high bits set in its emulated register. Zero
// extension into native i8 observes only the four logical source bits.
#layout = #hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer>]>
hal.executable private @subbyte_add_to_native_i8 {
  hal.executable.variant @vulkan target(<"vulkan-spirv", "vulkan-spirv-fb">) {
    hal.executable.export public @subbyte_add_to_native_i8 layout(#layout) <workgroup_size = [1: index, 1: index, 1: index]>
    builtin.module attributes {spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader, Int8, StorageBuffer8BitAccess], [SPV_KHR_8bit_storage]>, #spirv.resource_limits<>>} {
      // CHECK-LABEL: spirv.func @subbyte_add_to_native_i8()
      // CHECK: %[[SUM:.+]] = spirv.IAdd %{{.+}}, %{{.+}} : i32
      // CHECK: %[[MASK:.+]] = spirv.Constant 15 : i32
      // CHECK: %[[CLEAN:.+]] = spirv.BitwiseAnd %[[SUM]], %[[MASK]] : i32
      // CHECK: spirv.{{[SU]}}Convert %[[CLEAN]] : i32 to i8
      func.func @subbyte_add_to_native_i8() {
        %value = hal.interface.constant.load layout(#layout) ordinal(0) : i32
        %narrow = arith.trunci %value : i32 to i4
        %sum = arith.addi %narrow, %narrow : i4
        %extended = arith.extui %sum : i4 to i8
        %out = hal.interface.binding.subspan layout(#layout) binding(0) : memref<4xi8, #spirv.storage_class<StorageBuffer>>
        %zero = arith.constant 0 : index
        memref.store %extended, %out[%zero] : memref<4xi8, #spirv.storage_class<StorageBuffer>>
        return
      }
    }
  }
}
