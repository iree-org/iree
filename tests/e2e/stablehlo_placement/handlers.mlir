// RUN: iree-compile %s --iree-input-type=stablehlo \
// RUN:   --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-target-device=npu=local[1] \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-hal-default-device=cpu --compile-to=stream \
// RUN:   --mlir-print-ir-after=iree-stream-conversion -o /dev/null 2> %t
// RUN: FileCheck %s --check-prefix=Q < %t
// RUN: FileCheck %s --check-prefix=DQ < %t
// RUN: FileCheck %s --check-prefix=U < %t
// RUN: iree-compile %s --iree-input-type=stablehlo \
// RUN:   --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-target-device=npu=local[1] \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-hal-default-device=cpu | \
// RUN: iree-run-module --device=local-task --device=local-task --module=- \
// RUN:   --function=main --input="2x3xf32=-1.3 0.04 0.11 2.5 -9.0 0.35" \
// RUN:   --input=f32=0.07 --input=i64=2 \
// RUN:   --expected_output="2x3xi8=-17 3 4 38 -127 7" \
// RUN:   --expected_output="2x3xf32=-1.33 0.07 0.14 2.52 -9.03 0.35" \
// RUN:   --expected_output="2x3xf32=-1.33 0.07 0.14 3.52 -8.03 1.35" | \
// RUN: FileCheck %s --check-prefix=EXEC

// A registered handler that lowers (exporter quantize), one that declines on
// a runtime zero point (exporter dequantize), and an unknown composite, each
// in its own placement. The decompositions are the exporter's.

// Q-LABEL: util.func private @placed.quantized_decomposed.quantize_per_tensor.tensor(
// Q: stream.tensor.dispatch on(#hal.device.affinity<@npu>)
// Q: util.return

// DQ-LABEL: util.func private @placed.quantized_decomposed.dequantize_per_tensor.tensor(
// DQ: stream.async.transfer {{.+}} from(#hal.device.affinity<@npu>) -> to(#hal.device.affinity<@cpu>)
// DQ: stream.tensor.dispatch on(#hal.device.affinity<@cpu>)
// DQ: util.return

// U-LABEL: util.func private @placed.test.offset(
// U: stream.async.transfer {{.+}} from(#hal.device.affinity<@cpu>) -> to(#hal.device.affinity<@npu>)
// U: stream.tensor.dispatch on(#hal.device.affinity<@npu>)
// U: util.return

// EXEC: [SUCCESS]

func.func @main(%x: tensor<2x3xf32>, %scale: tensor<f32>, %zp: tensor<i64>) -> (tensor<2x3xi8>, tensor<2x3xf32>, tensor<2x3xf32>) {
  %q = stablehlo.composite "quantized_decomposed.quantize_per_tensor.tensor" %x, %scale, %zp {
    composite_attributes = {dtype = "int8", quant_max = 127 : i64, quant_min = -128 : i64, iree.affinity = #hal.device.promise<@npu>},
    decomposition = @q_impl, version = 1 : i32
  } : (tensor<2x3xf32>, tensor<f32>, tensor<i64>) -> tensor<2x3xi8>
  %dq = stablehlo.composite "quantized_decomposed.dequantize_per_tensor.tensor" %q, %scale, %zp {
    composite_attributes = {dtype = "int8", out_dtype = "float32", quant_max = 127 : i64, quant_min = -128 : i64, iree.affinity = #hal.device.promise<@cpu>},
    decomposition = @dq_impl, version = 1 : i32
  } : (tensor<2x3xi8>, tensor<f32>, tensor<i64>) -> tensor<2x3xf32>
  %u = stablehlo.composite "test.offset" %dq {
    composite_attributes = {iree.affinity = #hal.device.promise<@npu>},
    decomposition = @offset
  } : (tensor<2x3xf32>) -> tensor<2x3xf32>
  return %q, %dq, %u : tensor<2x3xi8>, tensor<2x3xf32>, tensor<2x3xf32>
}
  func.func private @q_impl(%arg0: tensor<2x3xf32>, %arg1: tensor<f32>, %arg2: tensor<i64>) -> tensor<2x3xi8> {
    %cst = stablehlo.constant dense<1.270000e+02> : tensor<f32>
    %cst_0 = stablehlo.constant dense<-1.280000e+02> : tensor<f32>
    %cst_1 = stablehlo.constant dense<1.000000e+00> : tensor<f64>
    %0 = stablehlo.convert %arg1 : (tensor<f32>) -> tensor<f64>
    %1 = stablehlo.divide %cst_1, %0 : tensor<f64>
    %2 = stablehlo.convert %1 : (tensor<f64>) -> tensor<f32>
    %3 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %4 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
    %5 = stablehlo.multiply %arg0, %4 : tensor<2x3xf32>
    %6 = stablehlo.round_nearest_even %5 : tensor<2x3xf32>
    %7 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
    %8 = stablehlo.add %6, %7 : tensor<2x3xf32>
    %9 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
    %10 = stablehlo.maximum %8, %9 : tensor<2x3xf32>
    %11 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
    %12 = stablehlo.minimum %10, %11 : tensor<2x3xf32>
    %13 = stablehlo.convert %12 : (tensor<2x3xf32>) -> tensor<2x3xi8>
    return %13 : tensor<2x3xi8>
  }
  func.func private @dq_impl(%arg0: tensor<2x3xi8>, %arg1: tensor<f32>, %arg2: tensor<i64>) -> tensor<2x3xf32> {
    %0 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %1 = stablehlo.convert %arg0 : (tensor<2x3xi8>) -> tensor<2x3xf32>
    %2 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
    %3 = stablehlo.subtract %1, %2 : tensor<2x3xf32>
    %4 = stablehlo.broadcast_in_dim %arg1, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
    %5 = stablehlo.multiply %3, %4 : tensor<2x3xf32>
    return %5 : tensor<2x3xf32>
  }
func.func private @offset(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %0 = stablehlo.iota dim = 0 : tensor<2x3xf32>
  %1 = stablehlo.add %arg0, %0 : tensor<2x3xf32>
  return %1 : tensor<2x3xf32>
}
