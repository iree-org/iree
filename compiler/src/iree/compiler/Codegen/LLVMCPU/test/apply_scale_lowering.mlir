// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(builtin.module(iree-convert-to-llvm))))' %s | FileCheck %s

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_embedded_elf_riscv_64_ = #hal.executable.target<"llvm-cpu", "embedded-elf-riscv_64", {
  cpu_features = "+m,+a,+f,+d,+c",
  data_layout = "e-m:e-p:64:64-i64:64-i128:128-n64-S128",
  native_vector_size = 512 : index,
  target_triple = "riscv64-none-elf"
}>
#map = affine_map<()[s0] -> (s0 ceildiv 2)>
#translation = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<DoubleTilingExpert>>
hal.executable private @apply_scale_no_vector_feature {
  hal.executable.variant public @embedded_elf_riscv_64 target(#executable_target_embedded_elf_riscv_64_) {
    hal.executable.export public @apply_scale_no_vector_feature ordinal(0) layout(#pipeline_layout) count(%arg0: !hal.device, %arg1: index, %arg2: index, %arg3: index) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %0 = affine.apply #map()[%arg1]
      hal.return %0, %c1, %c1 : index, index, index
    } attributes {translation_info = #translation}
    builtin.module {
      func.func @apply_scale_no_vector_feature() {
        %cst = arith.constant dense<19689> : vector<2xi32>
        %cst_0 = arith.constant dense<15> : vector<2xi8>
        %c0 = arith.constant 0 : index
        %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) : memref<2xi32>
        %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) : memref<2xi32>
        %2 = vector.load %0[%c0] : memref<2xi32>, vector<2xi32>
        %3 = tosa.apply_scale %2, %cst, %cst_0 rounding_mode<SINGLE_ROUND> : (vector<2xi32>, vector<2xi32>, vector<2xi8>) -> vector<2xi32>
        vector.store %3, %1[%c0] : memref<2xi32>, vector<2xi32>
        return
      }
    }
  }
}

// 64-bit lowering is used by default if no vector features are provided.
// TODO(diegocaballero): We shouldn't vectorize the code if no vector features
// are provided.
// CHECK-LABEL: llvm.func @apply_scale_no_vector_feature
//       CHECK:   %[[ADD:.*]] = llvm.add %{{.*}}, %{{.*}} : vector<2xi64>
//  CHECK-NEXT:   %[[SHR:.*]] = llvm.ashr %[[ADD]], %{{.*}} : vector<2xi64>
//  CHECK-NEXT:   llvm.trunc %[[SHR]] : vector<2xi64> to vector<2xi32>

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_embedded_elf_riscv_64_ = #hal.executable.target<"llvm-cpu", "embedded-elf-riscv_64", {
  cpu_features = "+m,+a,+f,+d,+c,+zvl512b,+v",
  data_layout = "e-m:e-p:64:64-i64:64-i128:128-n64-S128",
  native_vector_size = 512 : index,
  target_triple = "riscv64-none-elf"
}>
#map = affine_map<()[s0] -> (s0 ceildiv 2)>
#translation = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<DoubleTilingExpert>>
hal.executable private @apply_scale_v {
  hal.executable.variant public @embedded_elf_riscv_64 target(#executable_target_embedded_elf_riscv_64_) {
    hal.executable.export public @apply_scale_v ordinal(0) layout(#pipeline_layout) count(%arg0: !hal.device, %arg1: index, %arg2: index, %arg3: index) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %0 = affine.apply #map()[%arg1]
      hal.return %0, %c1, %c1 : index, index, index
    } attributes {translation_info = #translation}
    builtin.module {
      func.func @apply_scale_v() {
        %cst = arith.constant dense<19689> : vector<2xi32>
        %cst_0 = arith.constant dense<15> : vector<2xi8>
        %c0 = arith.constant 0 : index
        %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) : memref<2xi32>
        %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) : memref<2xi32>
        %2 = vector.load %0[%c0] : memref<2xi32>, vector<2xi32>
        %3 = tosa.apply_scale %2, %cst, %cst_0 rounding_mode<SINGLE_ROUND> : (vector<2xi32>, vector<2xi32>, vector<2xi8>) -> vector<2xi32>
        vector.store %3, %1[%c0] : memref<2xi32>, vector<2xi32>
        return
      }
    }
  }
}

// 64-bit lowering is used with '+v'.
// CHECK-LABEL: llvm.func @apply_scale_v
//       CHECK:   %[[ADD:.*]] = llvm.add %{{.*}}, %{{.*}} : vector<2xi64>
//  CHECK-NEXT:   %[[SHR:.*]] = llvm.ashr %[[ADD]], %{{.*}} : vector<2xi64>
//  CHECK-NEXT:   llvm.trunc %[[SHR]] : vector<2xi64> to vector<2xi32>

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_embedded_elf_riscv_64_ = #hal.executable.target<"llvm-cpu", "embedded-elf-riscv_64", {
  cpu_features = "+m,+a,+f,+d,+c,+zvl512b,+zve64x",
  data_layout = "e-m:e-p:64:64-i64:64-i128:128-n64-S128",
  native_vector_size = 512 : index,
  target_triple = "riscv64-none-elf"
}>
#map = affine_map<()[s0] -> (s0 ceildiv 2)>
#translation = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<DoubleTilingExpert>>
hal.executable private @apply_scale_zve64x {
  hal.executable.variant public @embedded_elf_riscv_64 target(#executable_target_embedded_elf_riscv_64_) {
    hal.executable.export public @apply_scale_zve64x ordinal(0) layout(#pipeline_layout) count(%arg0: !hal.device, %arg1: index, %arg2: index, %arg3: index) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %0 = affine.apply #map()[%arg1]
      hal.return %0, %c1, %c1 : index, index, index
    } attributes {translation_info = #translation}
    builtin.module {
      func.func @apply_scale_zve64x() {
        %cst = arith.constant dense<19689> : vector<2xi32>
        %cst_0 = arith.constant dense<15> : vector<2xi8>
        %c0 = arith.constant 0 : index
        %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) : memref<2xi32>
        %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) : memref<2xi32>
        %2 = vector.load %0[%c0] : memref<2xi32>, vector<2xi32>
        %3 = tosa.apply_scale %2, %cst, %cst_0 rounding_mode<SINGLE_ROUND> : (vector<2xi32>, vector<2xi32>, vector<2xi8>) -> vector<2xi32>
        vector.store %3, %1[%c0] : memref<2xi32>, vector<2xi32>
        return
      }
    }
  }
}

// 64-bit lowering is used with '+zve64x'.
// CHECK-LABEL: llvm.func @apply_scale_zve64x
//       CHECK:   %[[ADD:.*]] = llvm.add %{{.*}}, %{{.*}} : vector<2xi64>
//  CHECK-NEXT:   %[[SHR:.*]] = llvm.ashr %[[ADD]], %{{.*}} : vector<2xi64>
//  CHECK-NEXT:   llvm.trunc %[[SHR]] : vector<2xi64> to vector<2xi32>

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_embedded_elf_riscv_64_ = #hal.executable.target<"llvm-cpu", "embedded-elf-riscv_64", {
  cpu_features = "+m,+a,+f,+d,+c,+zvl512b,+zve32x",
  data_layout = "e-m:e-p:64:64-i64:64-i128:128-n64-S128",
  native_vector_size = 512 : index,
  target_triple = "riscv64-none-elf"
}>
#map = affine_map<()[s0] -> (s0 ceildiv 2)>
#translation = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<DoubleTilingExpert>>
hal.executable private @apply_scale_zve32x {
  hal.executable.variant public @embedded_elf_riscv_64 target(#executable_target_embedded_elf_riscv_64_) {
    hal.executable.export public @apply_scale_zve32x ordinal(0) layout(#pipeline_layout) count(%arg0: !hal.device, %arg1: index, %arg2: index, %arg3: index) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %0 = affine.apply #map()[%arg1]
      hal.return %0, %c1, %c1 : index, index, index
    } attributes {translation_info = #translation}
    builtin.module {
      func.func @apply_scale_zve32x() {
        %cst = arith.constant dense<19689> : vector<2xi32>
        %cst_0 = arith.constant dense<15> : vector<2xi8>
        %c0 = arith.constant 0 : index
        %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) : memref<2xi32>
        %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) : memref<2xi32>
        %2 = vector.load %0[%c0] : memref<2xi32>, vector<2xi32>
        %3 = tosa.apply_scale %2, %cst, %cst_0 rounding_mode<SINGLE_ROUND> : (vector<2xi32>, vector<2xi32>, vector<2xi8>) -> vector<2xi32>
        vector.store %3, %1[%c0] : memref<2xi32>, vector<2xi32>
        return
      }
    }
  }
}

// 32-bit lowering is used with '+zve32x'. Note that the 32-bit lowering
// generates 64-bit mul operations that are decomposed into 32-bit operations by
// the LLVM backend. The backend expects both the low half to be an `llvm.mul` op.
// CHECK-LABEL: llvm.func @apply_scale_zve32x
//   CHECK-DAG:   %[[RHS:.+]]    = llvm.mlir.constant(dense<19689> : vector<2xi32>) : vector<2xi32>
//   CHECK-DAG:   %[[RHSEXT:.+]] = llvm.mlir.constant(dense<19689> : vector<2xi64>) : vector<2xi64>
//       CHECK:   %[[LHS:.+]]    = llvm.load %{{.+}} <alignment = 4> : !llvm.ptr -> vector<2xi32>
//       CHECK:   %[[LHSEXT:.+]] = llvm.sext %[[LHS]] : vector<2xi32> to vector<2xi64>
//       CHECK:   %[[MULEXT:.*]] = llvm.mul %[[LHSEXT]], %[[RHSEXT]] : vector<2xi64>
//       CHECK:   %[[MULLOW:.*]] = llvm.mul %[[LHS]], %[[RHS]] : vector<2xi32>
//       CHECK:   %[[SHR:.*]]    = llvm.lshr %[[MULEXT]], %{{.*}} : vector<2xi64>
//  CHECK-NEXT:   llvm.trunc %[[SHR]] : vector<2xi64> to vector<2xi32>

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_embedded_elf_riscv_64_ = #hal.executable.target<"llvm-cpu", "embedded-elf-riscv_64", {
  cpu_features = "+m,+a,+f,+d,+c,+zvl512b,+zve32f",
  data_layout = "e-m:e-p:64:64-i64:64-i128:128-n64-S128",
  native_vector_size = 512 : index,
  target_triple = "riscv64-none-elf"
}>
#map = affine_map<()[s0] -> (s0 ceildiv 2)>
#translation = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<DoubleTilingExpert>>
hal.executable private @apply_scale_zve32f {
  hal.executable.variant public @embedded_elf_riscv_64 target(#executable_target_embedded_elf_riscv_64_) {
    hal.executable.export public @apply_scale_zve32f ordinal(0) layout(#pipeline_layout) count(%arg0: !hal.device, %arg1: index, %arg2: index, %arg3: index) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %0 = affine.apply #map()[%arg1]
      hal.return %0, %c1, %c1 : index, index, index
    } attributes {translation_info = #translation}
    builtin.module {
      func.func @apply_scale_zve32f() {
        %cst = arith.constant dense<19689> : vector<2xi32>
        %cst_0 = arith.constant dense<15> : vector<2xi8>
        %c0 = arith.constant 0 : index
        %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) : memref<2xi32>
        %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) : memref<2xi32>
        %2 = vector.load %0[%c0] : memref<2xi32>, vector<2xi32>
        %3 = tosa.apply_scale %2, %cst, %cst_0 rounding_mode<SINGLE_ROUND> : (vector<2xi32>, vector<2xi32>, vector<2xi8>) -> vector<2xi32>
        vector.store %3, %1[%c0] : memref<2xi32>, vector<2xi32>
        return
      }
    }
  }
}

// 32-bit lowering is used with '+zve32f'. Note that the 32-bit lowering
// generates 64-bit mul operations that are decomposed into 32-bit operations by
// the LLVM backend. The backend expects both the low half to be an `llvm.mul` op.
// CHECK-LABEL: llvm.func @apply_scale_zve32f
//   CHECK-DAG:   %[[RHS:.+]]    = llvm.mlir.constant(dense<19689> : vector<2xi32>) : vector<2xi32>
//   CHECK-DAG:   %[[RHSEXT:.+]] = llvm.mlir.constant(dense<19689> : vector<2xi64>) : vector<2xi64>
//       CHECK:   %[[LHS:.+]]    = llvm.load %{{.+}} <alignment = 4> : !llvm.ptr -> vector<2xi32>
//       CHECK:   %[[LHSEXT:.+]] = llvm.sext %[[LHS]] : vector<2xi32> to vector<2xi64>
//       CHECK:   %[[MULEXT:.*]] = llvm.mul %[[LHSEXT]], %[[RHSEXT]] : vector<2xi64>
//       CHECK:   %[[MULLOW:.*]] = llvm.mul %[[LHS]], %[[RHS]] : vector<2xi32>
//       CHECK:   %[[SHR:.*]]    = llvm.lshr %[[MULEXT]], %{{.*}} : vector<2xi64>
//  CHECK-NEXT:   llvm.trunc %[[SHR]] : vector<2xi64> to vector<2xi32>

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_embedded_elf_arm_64_ = #hal.executable.target<"llvm-cpu", "embedded-elf-arm_64", {
  cpu_features = "+neon",
  data_layout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128",
  native_vector_size = 16 : index,
  target_triple = "aarch64-none-elf"
}>
#translation = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<DoubleTilingExpert>>
hal.executable private @apply_scale_neon_double_round {
  hal.executable.variant public @embedded_elf_arm_64 target(#executable_target_embedded_elf_arm_64_) {
    hal.executable.export public @apply_scale_neon_double_round ordinal(0) layout(#pipeline_layout) count(%arg0: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    } attributes {translation_info = #translation}
    builtin.module {
      func.func @apply_scale_neon_double_round() {
        %c0 = arith.constant 0 : index
        %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) : memref<16xi32>
        %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) : memref<16xi32>
        %2 = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) alignment(64) offset(%c0) : memref<16xi8>
        %3 = hal.interface.binding.subspan layout(#pipeline_layout) binding(3) alignment(64) offset(%c0) : memref<16xi32>
        %value = vector.load %0[%c0] : memref<16xi32>, vector<4xi32>
        %multiplier = vector.load %1[%c0] : memref<16xi32>, vector<4xi32>
        %shift = vector.load %2[%c0] : memref<16xi8>, vector<4xi8>
        %result = tosa.apply_scale %value, %multiplier, %shift rounding_mode<DOUBLE_ROUND> : (vector<4xi32>, vector<4xi32>, vector<4xi8>) -> vector<4xi32>
        vector.store %result, %3[%c0] : memref<16xi32>, vector<4xi32>
        return
      }
    }
  }
}

// On AArch64, fixed i32 vectors are lowered two lanes at a time: the 64-bit
// product plus TOSA's double rounding term is shifted right by srshl, which
// also adds TOSA's rounding term.
// CHECK-LABEL: llvm.func @apply_scale_neon_double_round
//       CHECK:   %[[VALUE:.+]] = llvm.load {{.+}} -> vector<4xi32>
//       CHECK:   %[[SHIFT:.+]] = llvm.load {{.+}} -> vector<4xi8>
//       CHECK:   %[[SHIFT32:.+]] = llvm.zext %[[SHIFT]] : vector<4xi8> to vector<4xi32>
//       CHECK:   %[[NEG_SHIFT:.+]] = llvm.sub %{{.+}}, %[[SHIFT32]] : vector<4xi32>
//       CHECK:   %[[IS_LONG:.+]] = llvm.icmp "slt" %[[NEG_SHIFT]]
//       CHECK:   %[[SIGN:.+]] = llvm.and %[[VALUE]]
//       CHECK:   %[[TERM:.+]] = llvm.or %[[SIGN]]
//       CHECK:   %[[MASK:.+]] = llvm.sext %[[IS_LONG]] : vector<4xi1> to vector<4xi32>
//       CHECK:   %[[DOUBLE_ROUND:.+]] = llvm.and %[[TERM]], %[[MASK]]
//       CHECK:   %[[PRODUCT:.+]] = llvm.mul %{{.+}}, %{{.+}} : vector<2xi64>
//       CHECK:   %[[DOUBLE_ROUND_HALF:.+]] = llvm.shufflevector %[[DOUBLE_ROUND]], %[[DOUBLE_ROUND]] [0, 1]
//       CHECK:   %[[DOUBLE_ROUND_WIDE:.+]] = llvm.sext %[[DOUBLE_ROUND_HALF]] : vector<2xi32> to vector<2xi64>
//       CHECK:   %[[SUM:.+]] = llvm.add %[[PRODUCT]], %[[DOUBLE_ROUND_WIDE]] : vector<2xi64>
//       CHECK:   %[[NEG_SHIFT_HALF:.+]] = llvm.shufflevector %[[NEG_SHIFT]], %[[NEG_SHIFT]] [0, 1]
//       CHECK:   %[[NEG_SHIFT_WIDE:.+]] = llvm.sext %[[NEG_SHIFT_HALF]] : vector<2xi32> to vector<2xi64>
//       CHECK:   %[[SHIFTED:.+]] = llvm.call_intrinsic "llvm.aarch64.neon.srshl"(%[[SUM]], %[[NEG_SHIFT_WIDE]]) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
//       CHECK:   %[[LOW:.+]] = llvm.trunc %[[SHIFTED]] : vector<2xi64> to vector<2xi32>
//       CHECK:   llvm.call_intrinsic "llvm.aarch64.neon.srshl"
//       CHECK:   %[[HIGH:.+]] = llvm.trunc
//       CHECK:   %[[RESULT:.+]] = llvm.shufflevector %[[LOW]], %[[HIGH]] [0, 1, 2, 3]
//       CHECK:   llvm.store %[[RESULT]]

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_embedded_elf_arm_64_ = #hal.executable.target<"llvm-cpu", "embedded-elf-arm_64", {
  cpu_features = "+neon",
  data_layout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128",
  native_vector_size = 16 : index,
  target_triple = "aarch64-none-elf"
}>
#translation = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<DoubleTilingExpert>>
hal.executable private @apply_scale_neon_single_round {
  hal.executable.variant public @embedded_elf_arm_64 target(#executable_target_embedded_elf_arm_64_) {
    hal.executable.export public @apply_scale_neon_single_round ordinal(0) layout(#pipeline_layout) count(%arg0: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    } attributes {translation_info = #translation}
    builtin.module {
      func.func @apply_scale_neon_single_round() {
        %c0 = arith.constant 0 : index
        %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) : memref<16xi32>
        %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) : memref<16xi32>
        %2 = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) alignment(64) offset(%c0) : memref<16xi8>
        %3 = hal.interface.binding.subspan layout(#pipeline_layout) binding(3) alignment(64) offset(%c0) : memref<16xi32>
        %value = vector.load %0[%c0] : memref<16xi32>, vector<4xi32>
        %multiplier = vector.load %1[%c0] : memref<16xi32>, vector<4xi32>
        %shift = vector.load %2[%c0] : memref<16xi8>, vector<4xi8>
        %result = tosa.apply_scale %value, %multiplier, %shift rounding_mode<SINGLE_ROUND> : (vector<4xi32>, vector<4xi32>, vector<4xi8>) -> vector<4xi32>
        vector.store %result, %3[%c0] : memref<16xi32>, vector<4xi32>
        return
      }
    }
  }
}

// With single rounding, the rounding of srshl is the only one.
// CHECK-LABEL: llvm.func @apply_scale_neon_single_round
//   CHECK-NOT:   llvm.icmp
//       CHECK:   %[[PRODUCT:.+]] = llvm.mul %{{.+}}, %{{.+}} : vector<2xi64>
//   CHECK-NOT:   llvm.add
//       CHECK:   llvm.call_intrinsic "llvm.aarch64.neon.srshl"(%[[PRODUCT]], %{{.+}}) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_embedded_elf_arm_64_ = #hal.executable.target<"llvm-cpu", "embedded-elf-arm_64", {
  cpu_features = "+neon",
  data_layout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128",
  native_vector_size = 16 : index,
  target_triple = "aarch64-none-elf"
}>
#translation = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<DoubleTilingExpert>>
hal.executable private @apply_scale_neon_chunks {
  hal.executable.variant public @embedded_elf_arm_64 target(#executable_target_embedded_elf_arm_64_) {
    hal.executable.export public @apply_scale_neon_chunks ordinal(0) layout(#pipeline_layout) count(%arg0: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    } attributes {translation_info = #translation}
    builtin.module {
      func.func @apply_scale_neon_chunks() {
        %c0 = arith.constant 0 : index
        %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) : memref<16xi32>
        %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) : memref<16xi32>
        %2 = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) alignment(64) offset(%c0) : memref<16xi8>
        %3 = hal.interface.binding.subspan layout(#pipeline_layout) binding(3) alignment(64) offset(%c0) : memref<16xi32>
        %value_1d = vector.load %0[%c0] : memref<16xi32>, vector<16xi32>
        %multiplier_1d = vector.load %1[%c0] : memref<16xi32>, vector<16xi32>
        %shift_1d = vector.load %2[%c0] : memref<16xi8>, vector<16xi8>
        %value = vector.shape_cast %value_1d : vector<16xi32> to vector<2x8xi32>
        %multiplier = vector.shape_cast %multiplier_1d : vector<16xi32> to vector<2x8xi32>
        %shift = vector.shape_cast %shift_1d : vector<16xi8> to vector<2x8xi8>
        %result = tosa.apply_scale %value, %multiplier, %shift rounding_mode<DOUBLE_ROUND> : (vector<2x8xi32>, vector<2x8xi32>, vector<2x8xi8>) -> vector<2x8xi32>
        %result_1d = vector.shape_cast %result : vector<2x8xi32> to vector<16xi32>
        vector.store %result_1d, %3[%c0] : memref<16xi32>, vector<16xi32>
        return
      }
    }
  }
}

// Wider and n-D vectors are lowered in chunks of 4 lanes.
// CHECK-LABEL: llvm.func @apply_scale_neon_chunks
//   CHECK-NOT:   llvm.ashr
// CHECK-COUNT-8: llvm.call_intrinsic "llvm.aarch64.neon.srshl"({{.+}}) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
//   CHECK-NOT:   llvm.aarch64.neon.srshl
//   CHECK-NOT:   llvm.ashr

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_embedded_elf_arm_64_ = #hal.executable.target<"llvm-cpu", "embedded-elf-arm_64", {
  cpu_features = "+neon",
  data_layout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128",
  native_vector_size = 16 : index,
  target_triple = "aarch64-none-elf"
}>
#translation = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<DoubleTilingExpert>>
hal.executable private @apply_scale_neon_constant_long_shift {
  hal.executable.variant public @embedded_elf_arm_64 target(#executable_target_embedded_elf_arm_64_) {
    hal.executable.export public @apply_scale_neon_constant_long_shift ordinal(0) layout(#pipeline_layout) count(%arg0: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    } attributes {translation_info = #translation}
    builtin.module {
      func.func @apply_scale_neon_constant_long_shift() {
        %c0 = arith.constant 0 : index
        %multiplier = arith.constant dense<[1518500250, 1073741824, -1, 2147483647]> : vector<4xi32>
        %shift = arith.constant dense<[31, 32, 40, 62]> : vector<4xi8>
        %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) : memref<16xi32>
        %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) : memref<16xi32>
        %value = vector.load %0[%c0] : memref<16xi32>, vector<4xi32>
        %result = tosa.apply_scale %value, %multiplier, %shift rounding_mode<DOUBLE_ROUND> : (vector<4xi32>, vector<4xi32>, vector<4xi8>) -> vector<4xi32>
        vector.store %result, %1[%c0] : memref<16xi32>, vector<4xi32>
        return
      }
    }
  }
}

// With constant operands, every shift in [31, 62] and no INT32_MIN multiplier,
// the multiply stays in 32-bit lanes.
// CHECK-LABEL: llvm.func @apply_scale_neon_constant_long_shift
//   CHECK-NOT:   xi64>
//       CHECK:   %[[Q:.+]] = llvm.call_intrinsic "llvm.aarch64.neon.sqrdmulh"
//       CHECK:   %[[Q_DOUBLE:.+]] = llvm.add %[[Q]]
//       CHECK:   llvm.call_intrinsic "llvm.aarch64.neon.srshl"(%[[Q_DOUBLE]], %{{.+}}) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
//   CHECK-NOT:   xi64>

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_embedded_elf_arm_64_ = #hal.executable.target<"llvm-cpu", "embedded-elf-arm_64", {
  cpu_features = "+neon",
  data_layout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128",
  native_vector_size = 16 : index,
  target_triple = "aarch64-none-elf"
}>
#translation = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<DoubleTilingExpert>>
hal.executable private @apply_scale_neon_constant_short_shift {
  hal.executable.variant public @embedded_elf_arm_64 target(#executable_target_embedded_elf_arm_64_) {
    hal.executable.export public @apply_scale_neon_constant_short_shift ordinal(0) layout(#pipeline_layout) count(%arg0: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    } attributes {translation_info = #translation}
    builtin.module {
      func.func @apply_scale_neon_constant_short_shift() {
        %c0 = arith.constant 0 : index
        %multiplier = arith.constant dense<[1518500250, 1073741824, -1, 2147483647]> : vector<4xi32>
        %shift = arith.constant dense<[12, 32, 40, 62]> : vector<4xi8>
        %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) : memref<16xi32>
        %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) : memref<16xi32>
        %value = vector.load %0[%c0] : memref<16xi32>, vector<4xi32>
        %result = tosa.apply_scale %value, %multiplier, %shift rounding_mode<DOUBLE_ROUND> : (vector<4xi32>, vector<4xi32>, vector<4xi8>) -> vector<4xi32>
        vector.store %result, %1[%c0] : memref<16xi32>, vector<4xi32>
        return
      }
    }
  }
}

// A constant shift below 31 takes the 64-bit products.
// CHECK-LABEL: llvm.func @apply_scale_neon_constant_short_shift
//   CHECK-NOT:   llvm.aarch64.neon.sqrdmulh
// CHECK-COUNT-2: llvm.call_intrinsic "llvm.aarch64.neon.srshl"({{.+}}) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_embedded_elf_arm_64_ = #hal.executable.target<"llvm-cpu", "embedded-elf-arm_64", {
  cpu_features = "+neon",
  data_layout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128",
  native_vector_size = 16 : index,
  target_triple = "aarch64-none-elf"
}>
#translation = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<DoubleTilingExpert>>
hal.executable private @apply_scale_neon_unsupported_lanes {
  hal.executable.variant public @embedded_elf_arm_64 target(#executable_target_embedded_elf_arm_64_) {
    hal.executable.export public @apply_scale_neon_unsupported_lanes ordinal(0) layout(#pipeline_layout) count(%arg0: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    } attributes {translation_info = #translation}
    builtin.module {
      func.func @apply_scale_neon_unsupported_lanes() {
        %c0 = arith.constant 0 : index
        %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) : memref<16xi32>
        %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) : memref<16xi32>
        %2 = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) alignment(64) offset(%c0) : memref<16xi8>
        %3 = hal.interface.binding.subspan layout(#pipeline_layout) binding(3) alignment(64) offset(%c0) : memref<16xi32>
        %value = vector.load %0[%c0] : memref<16xi32>, vector<2xi32>
        %multiplier = vector.load %1[%c0] : memref<16xi32>, vector<2xi32>
        %shift = vector.load %2[%c0] : memref<16xi8>, vector<2xi8>
        %result = tosa.apply_scale %value, %multiplier, %shift rounding_mode<DOUBLE_ROUND> : (vector<2xi32>, vector<2xi32>, vector<2xi8>) -> vector<2xi32>
        vector.store %result, %3[%c0] : memref<16xi32>, vector<2xi32>
        return
      }
    }
  }
}

// Vectors whose lane count is not a multiple of 4 keep the 64-bit lowering.
// CHECK-LABEL: llvm.func @apply_scale_neon_unsupported_lanes
//   CHECK-NOT:   llvm.aarch64.neon
//       CHECK:   llvm.ashr %{{.+}}, %{{.+}} : vector<2xi64>

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_embedded_elf_arm_64_ = #hal.executable.target<"llvm-cpu", "embedded-elf-arm_64", {
  cpu_features = "+sve",
  data_layout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128",
  native_vector_size = 16 : index,
  target_triple = "aarch64-none-elf"
}>
#translation = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<DoubleTilingExpert>>
hal.executable private @apply_scale_scalable {
  hal.executable.variant public @embedded_elf_arm_64 target(#executable_target_embedded_elf_arm_64_) {
    hal.executable.export public @apply_scale_scalable ordinal(0) layout(#pipeline_layout) count(%arg0: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    } attributes {translation_info = #translation}
    builtin.module {
      func.func @apply_scale_scalable() {
        %c0 = arith.constant 0 : index
        %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) : memref<16xi32>
        %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) : memref<16xi32>
        %2 = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) alignment(64) offset(%c0) : memref<16xi8>
        %3 = hal.interface.binding.subspan layout(#pipeline_layout) binding(3) alignment(64) offset(%c0) : memref<16xi32>
        %value = vector.load %0[%c0] : memref<16xi32>, vector<[4]xi32>
        %multiplier = vector.load %1[%c0] : memref<16xi32>, vector<[4]xi32>
        %shift = vector.load %2[%c0] : memref<16xi8>, vector<[4]xi8>
        %result = tosa.apply_scale %value, %multiplier, %shift rounding_mode<DOUBLE_ROUND> : (vector<[4]xi32>, vector<[4]xi32>, vector<[4]xi8>) -> vector<[4]xi32>
        vector.store %result, %3[%c0] : memref<16xi32>, vector<[4]xi32>
        return
      }
    }
  }
}

// Scalable vectors keep the 64-bit lowering.
// CHECK-LABEL: llvm.func @apply_scale_scalable
//   CHECK-NOT:   llvm.aarch64.neon
//       CHECK:   llvm.ashr %{{.+}}, %{{.+}} : vector<[4]xi64>
