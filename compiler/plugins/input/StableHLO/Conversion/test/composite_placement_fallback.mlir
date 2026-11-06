// RUN: iree-compile --split-input-file --iree-input-type=stablehlo \
// RUN:   --compile-to=input --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-target-device=npu=local[1] \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu %s \
// RUN:   | FileCheck %s --check-prefix=INPUT --implicit-check-not=@dsp
// RUN: iree-compile --split-input-file --iree-input-type=stablehlo \
// RUN:   --compile-to=stream --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-target-device=npu=local[1] --iree-hal-default-device=npu \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --mlir-print-ir-after=iree-stream-conversion %s -o /dev/null 2> %t
// RUN: FileCheck %s --check-prefix=NPU \
// RUN:   --implicit-check-not='affinity<@dsp>' < %t
// RUN: FileCheck %s --check-prefix=REMARK < %t
// RUN: FileCheck %s --check-prefix=CPU < %t
// RUN: iree-compile --split-input-file --iree-input-type=stablehlo \
// RUN:   --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-target-device=npu=local[1] --iree-hal-default-device=npu \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu %s -o /dev/null

// A registered composite on an absent device bypasses its handler and inlines
// the decomposition; on a present device the handler runs in the wrapper.
// REMARK-DAG: remark: composite 'torch.scaled_dot_product_attention' version 1 requested #hal.device.promise<@dsp>; missing #hal.device.promise<@dsp>; decomposing in the enclosing placement context, registered specialization bypassed
// REMARK-DAG: remark: composite 'test.outer_absent' version 0 requested #hal.device.promise<@dsp>; missing #hal.device.promise<@dsp>; decomposing in the enclosing placement context
// REMARK-DAG: remark: composite 'test.inner_absent' version 0 requested #hal.device.promise<@dsp>; missing #hal.device.promise<@dsp>; decomposing in the enclosing placement context
// INPUT-LABEL: util.func public @registered(
// INPUT-NOT: iree_linalg_ext.attention
// INPUT: linalg.batch_matmul
// INPUT: linalg.batch_matmul
// INPUT: util.call @placed.torch.scaled_dot_product_attention(
// INPUT-LABEL: util.func private @placed.torch.scaled_dot_product_attention(
// INPUT: iree_linalg_ext.attention
func.func @registered(%q: tensor<2x3x5x4xf32>, %k: tensor<2x3x7x4xf32>, %v: tensor<2x3x7x6xf32>) -> (tensor<2x3x5x6xf32>, tensor<2x3x5x6xf32>) {
  %0 = stablehlo.composite "torch.scaled_dot_product_attention" %q, %k, %v {
    composite_attributes = {enable_gqa = false, is_causal = false, iree.affinity = #hal.device.promise<@dsp>},
    decomposition = @sdpa_impl, version = 1 : i32
  } : (tensor<2x3x5x4xf32>, tensor<2x3x7x4xf32>, tensor<2x3x7x6xf32>) -> tensor<2x3x5x6xf32>
  %1 = stablehlo.composite "torch.scaled_dot_product_attention" %q, %k, %v {
    composite_attributes = {enable_gqa = false, is_causal = false, iree.affinity = #hal.device.promise<@npu>},
    decomposition = @sdpa_impl, version = 1 : i32
  } : (tensor<2x3x5x4xf32>, tensor<2x3x7x4xf32>, tensor<2x3x7x6xf32>) -> tensor<2x3x5x6xf32>
  return %0, %1 : tensor<2x3x5x6xf32>, tensor<2x3x5x6xf32>
}
func.func private @sdpa_impl(%q: tensor<2x3x5x4xf32>, %k: tensor<2x3x7x4xf32>, %v: tensor<2x3x7x6xf32>) -> tensor<2x3x5x6xf32> {
  %0 = stablehlo.dot_general %q, %k, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3] : (tensor<2x3x5x4xf32>, tensor<2x3x7x4xf32>) -> tensor<2x3x5x7xf32>
  %1 = stablehlo.dot_general %0, %v, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<2x3x5x7xf32>, tensor<2x3x7x6xf32>) -> tensor<2x3x5x6xf32>
  return %1 : tensor<2x3x5x6xf32>
}

// -----

// An absent outer request decomposes in place and keeps its available inner
// placement; a CPU wrapper absorbs its absent inner request.
// NPU-LABEL: util.func private @placed.test.inner_npu(
// NPU: stream.tensor.dispatch on(#hal.device.affinity<@npu>)
// CPU-LABEL: util.func private @placed.test.outer_cpu(
// CPU-NOT: util.call
// CPU: stream.tensor.dispatch on(#hal.device.affinity<@cpu>)
// CPU-NOT: stream.tensor.dispatch
// CPU: util.return
func.func @nested(%arg0: tensor<4x3xf32>) -> (tensor<4x3xf32>, tensor<4x3xf32>) {
  %0 = stablehlo.composite "test.outer_absent" %arg0 {
    composite_attributes = {iree.affinity = #hal.device.promise<@dsp>},
    decomposition = @outer_absent
  } : (tensor<4x3xf32>) -> tensor<4x3xf32>
  %1 = stablehlo.composite "test.outer_cpu" %arg0 {
    composite_attributes = {iree.affinity = #hal.device.promise<@cpu>},
    decomposition = @outer_cpu
  } : (tensor<4x3xf32>) -> tensor<4x3xf32>
  return %0, %1 : tensor<4x3xf32>, tensor<4x3xf32>
}
func.func private @outer_absent(%arg0: tensor<4x3xf32>) -> tensor<4x3xf32> {
  %0 = stablehlo.composite "test.inner_npu" %arg0 {
    composite_attributes = {iree.affinity = #hal.device.promise<@npu>},
    decomposition = @negate
  } : (tensor<4x3xf32>) -> tensor<4x3xf32>
  return %0 : tensor<4x3xf32>
}
func.func private @outer_cpu(%arg0: tensor<4x3xf32>) -> tensor<4x3xf32> {
  %0 = stablehlo.exponential %arg0 : tensor<4x3xf32>
  %1 = stablehlo.composite "test.inner_absent" %0 {
    composite_attributes = {iree.affinity = #hal.device.promise<@dsp>},
    decomposition = @negate
  } : (tensor<4x3xf32>) -> tensor<4x3xf32>
  return %1 : tensor<4x3xf32>
}
func.func private @negate(%arg0: tensor<4x3xf32>) -> tensor<4x3xf32> {
  %0 = stablehlo.negate %arg0 : tensor<4x3xf32>
  return %0 : tensor<4x3xf32>
}
