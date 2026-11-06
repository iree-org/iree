// RUN: iree-compile --iree-hal-target-device=local --iree-hal-local-target-device-backends=vmvx %s -o %t.vmfb
// RUN: not iree-run-module --device=local-task --module=%t.vmfb --function=missing_query --input=2x3xf32=0 2>&1 | \
// RUN:  FileCheck %s --check-prefix=MISSING
// RUN: not iree-run-module --device=local-task --module=%t.vmfb --function=non_device_query --input=2x3xf32=0 2>&1 | \
// RUN:  FileCheck %s --check-prefix=NON-DEVICE

// A reflected argument device query that cannot place the inputs fails the
// run.

// MISSING: NOT_FOUND; no function `absent` exported by module
// MISSING: resolving argument device query `absent`
func.func @missing_query(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> attributes {
  iree.reflection = {iree.abi.argument_devices = "absent"}
} {
  return %arg0 : tensor<2x3xf32>
}

// NON-DEVICE: INVALID_ARGUMENT; argument device query `not_devices` returned a non-device for argument 0
func.func @non_device_query(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> attributes {
  iree.reflection = {iree.abi.argument_devices = "not_devices"}
} {
  return %arg0 : tensor<2x3xf32>
}

func.func @not_devices() -> tensor<2x3xf32> {
  %0 = arith.constant dense<1.0> : tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}
