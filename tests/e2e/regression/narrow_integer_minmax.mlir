// RUN: iree-run-mlir --Xcompiler,iree-hal-target-device=local --Xcompiler,iree-hal-local-target-device-backends=vmvx --function=minmax_i8 %s | FileCheck %s --check-prefix=I8
// RUN: iree-run-mlir --Xcompiler,iree-hal-target-device=local --Xcompiler,iree-hal-local-target-device-backends=llvm-cpu --function=minmax_i8 %s | FileCheck %s --check-prefix=I8
// RUN: iree-run-mlir --Xcompiler,iree-hal-target-device=local --Xcompiler,iree-hal-local-target-device-backends=vmvx --function=minmax_i16 %s | FileCheck %s --check-prefix=I16
// RUN: iree-run-mlir --Xcompiler,iree-hal-target-device=local --Xcompiler,iree-hal-local-target-device-backends=llvm-cpu --function=minmax_i16 %s | FileCheck %s --check-prefix=I16

// Regression tests for https://github.com/iree-org/iree/issues/25591.
// Keep the tensor extracts as host loads. Signed min/max must order -3 below 3,
// while unsigned min/max must order the loaded -3 above the constant -4.

// I8-LABEL: EXEC @minmax_i8
// I8-NEXT: result[0]: i32=-3
// I8-NEXT: result[1]: i32=3
// I8-NEXT: result[2]: i32=252
// I8-NEXT: result[3]: i32=253
func.func @minmax_i8() -> (i32, i32, i32, i32) {
  %a = util.unfoldable_constant dense<-3> : tensor<i8>
  %b = util.unfoldable_constant dense<3> : tensor<i8>
  %x = tensor.extract %a[] : tensor<i8>
  %y = tensor.extract %b[] : tensor<i8>
  %c = arith.constant -4 : i8
  %smin = arith.minsi %x, %y : i8
  %smax = arith.maxsi %x, %y : i8
  %umin = arith.minui %x, %c : i8
  %umax = arith.maxui %x, %c : i8
  %r0 = arith.extsi %smin : i8 to i32
  %r1 = arith.extsi %smax : i8 to i32
  %r2 = arith.extui %umin : i8 to i32
  %r3 = arith.extui %umax : i8 to i32
  return %r0, %r1, %r2, %r3 : i32, i32, i32, i32
}

// I16-LABEL: EXEC @minmax_i16
// I16-NEXT: result[0]: i32=-3
// I16-NEXT: result[1]: i32=3
// I16-NEXT: result[2]: i32=65532
// I16-NEXT: result[3]: i32=65533
func.func @minmax_i16() -> (i32, i32, i32, i32) {
  %a = util.unfoldable_constant dense<-3> : tensor<i16>
  %b = util.unfoldable_constant dense<3> : tensor<i16>
  %x = tensor.extract %a[] : tensor<i16>
  %y = tensor.extract %b[] : tensor<i16>
  %c = arith.constant -4 : i16
  %smin = arith.minsi %x, %y : i16
  %smax = arith.maxsi %x, %y : i16
  %umin = arith.minui %x, %c : i16
  %umax = arith.maxui %x, %c : i16
  %r0 = arith.extsi %smin : i16 to i32
  %r1 = arith.extsi %smax : i16 to i32
  %r2 = arith.extui %umin : i16 to i32
  %r3 = arith.extui %umax : i16 to i32
  return %r0, %r1, %r2, %r3 : i32, i32, i32, i32
}
