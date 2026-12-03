// The test also runs in host builds with only the Hexagon backend enabled.
// RUN: iree-compile --iree-hal-list-target-backends | FileCheck %s --check-prefix=BACKENDS
// RUN: iree-compile --iree-opt-const-eval=false --iree-hal-target-device=hexagon --compile-to=executable-sources %s | FileCheck %s
// RUN: not iree-compile --iree-opt-const-eval=false --iree-hal-target-device=hexagon %s -o %t.vmfb 2>&1 | FileCheck %s --check-prefix=LOWERING

// BACKENDS: {{^ *hexagon$}}
// CHECK: #hal.device.target<"hexagon", [#hal.executable.target<"hexagon", "embedded-elf-hexagon"
// CHECK: hal.executable.variant
// CHECK-SAME: target(<"hexagon", "embedded-elf-hexagon"
// CHECK: hal.executable.export public
// LOWERING: error: {{.*}}Hexagon executable lowering is not implemented

func.func @add(%lhs: tensor<128xi32>, %rhs: tensor<128xi32>) -> tensor<128xi32> {
  %result = arith.addi %lhs, %rhs : tensor<128xi32>
  return %result : tensor<128xi32>
}
