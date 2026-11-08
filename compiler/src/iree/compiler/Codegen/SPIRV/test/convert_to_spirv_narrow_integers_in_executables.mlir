// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(builtin.module(iree-convert-to-spirv))))' %s | FileCheck %s

// Without Int8 an i8 lives in an i32 with loose high bits: a signed compare
// and an unsigned division read it extended, and a leading-zero count drops
// the 24 extension bits.

#pipeline_layout = #hal.pipeline.layout<constants = 2, bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
hal.executable private @narrow_i8 {
  hal.executable.variant @vulkan target(<"vulkan-spirv", "vulkan-spirv-fb">) {
    hal.executable.export public @narrow_i8 layout(#pipeline_layout) <
      workgroup_size = [32: index, 1: index, 1: index]
    >
    builtin.module attributes {spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader], []>, #spirv.resource_limits<>>} {
      // CHECK-LABEL: spirv.func @narrow_i8()
      // CHECK:       %[[A:.+]] = spirv.BitwiseAnd %{{.+}}, %{{.+}} : i32
      // CHECK:       %[[B:.+]] = spirv.BitwiseAnd %{{.+}}, %{{.+}} : i32
      // CHECK:       %[[A_SHL:.+]] = spirv.ShiftLeftLogical %[[A]], %{{.+}} : i32, i32
      // CHECK:       %[[A_SEXT:.+]] = spirv.ShiftRightArithmetic %[[A_SHL]], %{{.+}} : i32, i32
      // CHECK:       %[[B_SHL:.+]] = spirv.ShiftLeftLogical %[[B]], %{{.+}} : i32, i32
      // CHECK:       %[[B_SEXT:.+]] = spirv.ShiftRightArithmetic %[[B_SHL]], %{{.+}} : i32, i32
      // CHECK:       spirv.SLessThan %[[A_SEXT]], %[[B_SEXT]] : i32
      // CHECK:       %[[A_ZEXT:.+]] = spirv.BitwiseAnd %[[A]], %{{.+}} : i32
      // CHECK:       %[[B_ZEXT:.+]] = spirv.BitwiseAnd %[[B]], %{{.+}} : i32
      // CHECK:       spirv.UDiv %[[A_ZEXT]], %[[B_ZEXT]] : i32
      // CHECK:       %[[CLZ32:.+]] = spirv.Select %{{.+}}, %{{.+}}, %{{.+}} : i1, i32
      // CHECK:       spirv.ISub %[[CLZ32]], %[[C24:.+]] : i32
      func.func @narrow_i8() {
        %c0 = arith.constant 0 : index
        %out = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<4xi32, #spirv.storage_class<StorageBuffer>>
        %wide_a = hal.interface.constant.load layout(#pipeline_layout) ordinal(0) : i32
        %wide_b = hal.interface.constant.load layout(#pipeline_layout) ordinal(1) : i32
        %a = arith.trunci %wide_a : i32 to i8
        %b = arith.trunci %wide_b : i32 to i8
        %lt = arith.cmpi slt, %a, %b : i8
        %q = arith.divui %a, %b : i8
        %clz = math.ctlz %a : i8
        %lt32 = arith.extui %lt : i1 to i32
        %q32 = arith.extui %q : i8 to i32
        %clz32 = arith.extui %clz : i8 to i32
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        memref.store %lt32, %out[%c0] : memref<4xi32, #spirv.storage_class<StorageBuffer>>
        memref.store %q32, %out[%c1] : memref<4xi32, #spirv.storage_class<StorageBuffer>>
        memref.store %clz32, %out[%c2] : memref<4xi32, #spirv.storage_class<StorageBuffer>>
        return
      }
    }
  }
}

// -----

// An index cast, an absolute value and a max reduction of an i8 read its
// sign-extended value.

#pipeline_layout = #hal.pipeline.layout<constants = 2, bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
hal.executable private @narrow_i8_signed_reads {
  hal.executable.variant @vulkan target(<"vulkan-spirv", "vulkan-spirv-fb">) {
    hal.executable.export public @narrow_i8_signed_reads layout(#pipeline_layout) <
      workgroup_size = [32: index, 1: index, 1: index]
    >
    builtin.module attributes {spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader], []>, #spirv.resource_limits<>>} {
      // CHECK-LABEL: spirv.func @narrow_i8_signed_reads()
      // CHECK:       %[[SUM:.+]] = spirv.IAdd
      // CHECK:       %[[SUM_SHL:.+]] = spirv.ShiftLeftLogical %[[SUM]], %{{.+}} : i32, i32
      // CHECK:       %[[INDEX:.+]] = spirv.ShiftRightArithmetic %[[SUM_SHL]], %{{.+}} : i32, i32
      // CHECK:       %[[ABS_SHL:.+]] = spirv.ShiftLeftLogical %[[SUM]], %{{.+}} : i32, i32
      // CHECK:       %[[ABS_IN:.+]] = spirv.ShiftRightArithmetic %[[ABS_SHL]], %{{.+}} : i32, i32
      // CHECK:       spirv.GL.SAbs %[[ABS_IN]] : i32
      // CHECK:       %[[PAIR:.+]] = spirv.CompositeConstruct %[[SUM]]
      // CHECK:       %[[PAIR_SHL:.+]] = spirv.ShiftLeftLogical %[[PAIR]]
      // CHECK:       %[[PAIR_SEXT:.+]] = spirv.ShiftRightArithmetic %[[PAIR_SHL]]
      // CHECK:       %[[LHS:.+]] = spirv.CompositeExtract %[[PAIR_SEXT]][0 : i32]
      // CHECK:       %[[RHS:.+]] = spirv.CompositeExtract %[[PAIR_SEXT]][1 : i32]
      // CHECK:       spirv.GL.SMax %[[LHS]], %[[RHS]] : i32
      // CHECK:       spirv.Store "StorageBuffer" %{{.+}}, %[[INDEX]] : i32
      func.func @narrow_i8_signed_reads() {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %out = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<4xi32, #spirv.storage_class<StorageBuffer>>
        %wide_a = hal.interface.constant.load layout(#pipeline_layout) ordinal(0) : i32
        %wide_b = hal.interface.constant.load layout(#pipeline_layout) ordinal(1) : i32
        %a = arith.trunci %wide_a : i32 to i8
        %b = arith.trunci %wide_b : i32 to i8
        %sum = arith.addi %a, %b : i8
        %index = arith.index_cast %sum : i8 to index
        %index32 = arith.index_cast %index : index to i32
        %abs = math.absi %sum : i8
        %abs32 = arith.extsi %abs : i8 to i32
        %pair = vector.from_elements %sum, %a : vector<2xi8>
        %max = vector.reduction <maxsi>, %pair : vector<2xi8> into i8
        %max32 = arith.extsi %max : i8 to i32
        memref.store %index32, %out[%c0] : memref<4xi32, #spirv.storage_class<StorageBuffer>>
        memref.store %abs32, %out[%c1] : memref<4xi32, #spirv.storage_class<StorageBuffer>>
        memref.store %max32, %out[%c2] : memref<4xi32, #spirv.storage_class<StorageBuffer>>
        return
      }
    }
  }
}

// -----

// Native narrow arithmetic stays narrow, but shader leading-zero counts need
// an i32 operand. The correction removes extension bits from the result.
#layout = #hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer>]>
hal.executable private @native_narrow_bit_counts {
  hal.executable.variant @vulkan target(<"vulkan-spirv", "vulkan-spirv-fb">) {
    hal.executable.export public @native_narrow_bit_counts layout(#layout) <workgroup_size = [1: index, 1: index, 1: index]>
    builtin.module attributes {spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader, Int8, Int16], []>, #spirv.resource_limits<>>} {
      // CHECK-LABEL: spirv.func @native_narrow_bit_counts()
      // CHECK: spirv.UDiv %{{.+}}, %{{.+}} : i8
      // CHECK: %[[WIDE:.+]] = spirv.UConvert %{{.+}} : i16 to i32
      // CHECK: spirv.GL.FindUMsb %[[WIDE]] : i32
      // CHECK: %[[CLZ:.+]] = spirv.Select %{{.+}}, %{{.+}}, %{{.+}} : i1, i32
      // CHECK: %[[CORRECTED:.+]] = spirv.ISub %[[CLZ]], %{{.+}} : i32
      // CHECK: spirv.{{[SU]}}Convert %[[CORRECTED]] : i32 to i16
      func.func @native_narrow_bit_counts() {
        %a = hal.interface.constant.load layout(#layout) ordinal(0) : i32
        %b = hal.interface.constant.load layout(#layout) ordinal(1) : i32
        %a8 = arith.trunci %a : i32 to i8
        %b8 = arith.trunci %b : i32 to i8
        %q = arith.divui %a8, %b8 : i8
        %q32 = arith.extui %q : i8 to i32
        %a16 = arith.trunci %a : i32 to i16
        %count = math.ctlz %a16 : i16
        %count32 = arith.extui %count : i16 to i32
        %out = hal.interface.binding.subspan layout(#layout) binding(0) : memref<2xi32, #spirv.storage_class<StorageBuffer>>
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        memref.store %q32, %out[%zero] : memref<2xi32, #spirv.storage_class<StorageBuffer>>
        memref.store %count32, %out[%one] : memref<2xi32, #spirv.storage_class<StorageBuffer>>
        return
      }
    }
  }
}
