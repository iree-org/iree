// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-linalg-ext-decompose-aggregated-ops{filter-ops=iree_linalg_ext.triangular_solve,iree_linalg_ext.cholesky}))" --split-input-file %s | FileCheck %s

// transpose of an upper a is lower: forward substitution reading a[j][i].
func.func @triangular_solve_upper_transpose(%a: tensor<3x4x4xf32>, %b: tensor<3x4x6xf32>) -> tensor<3x4x6xf32> {
  %init = tensor.empty() : tensor<3x4x6xf32>
  %0 = iree_linalg_ext.triangular_solve left_side(true) lower(false) unit_diagonal(false) transpose_a(transpose)
         ins(%a, %b : tensor<3x4x4xf32>, tensor<3x4x6xf32>) outs(%init : tensor<3x4x6xf32>) -> tensor<3x4x6xf32>
  return %0 : tensor<3x4x6xf32>
}
// CHECK-LABEL: func.func @triangular_solve_upper_transpose(
//  CHECK-SAME:   %[[A:[a-zA-Z0-9_]+]]: tensor<3x4x4xf32>, %[[B:[a-zA-Z0-9_]+]]: tensor<3x4x6xf32>
//       CHECK:   %[[INIT:.+]] = tensor.empty() : tensor<3x4x6xf32>
//       CHECK:   %[[RESULT:.+]] = scf.for %[[N:.+]] = %{{.+}} to %{{.+}} step %{{.+}} iter_args(%[[D0:.+]] = %[[INIT]])
//       CHECK:     scf.for %[[R:.+]] = %{{.+}} to %{{.+}} step %{{.+}} iter_args(%[[D1:.+]] = %[[D0]])
//       CHECK:       scf.for %[[I:.+]] = %{{.+}} to %{{.+}} step %{{.+}} iter_args(%[[D2:.+]] = %[[D1]])
//       CHECK:         %[[T0:.+]] = tensor.extract %[[B]][%[[N]], %[[I]], %[[R]]]
//       CHECK:         %[[T:.+]] = scf.for %[[J:.+]] = %{{.+}} to %[[I]] step %{{.+}} iter_args(%[[ACC:.+]] = %[[T0]])
//       CHECK:           %[[XJ:.+]] = tensor.extract %[[D2]][%[[N]], %[[J]], %[[R]]]
//       CHECK:           %[[AJI:.+]] = tensor.extract %[[A]][%[[N]], %[[J]], %[[I]]]
//       CHECK:           arith.mulf %[[AJI]], %[[XJ]]
//       CHECK:         %[[AII:.+]] = tensor.extract %[[A]][%[[N]], %[[I]], %[[I]]]
//       CHECK:         %[[XI:.+]] = arith.divf %[[T]], %[[AII]]
//       CHECK:         %[[NEXT:.+]] = tensor.insert %[[XI]] into %[[D2]][%[[N]], %[[I]], %[[R]]]
//       CHECK:         scf.yield %[[NEXT]]
//       CHECK:   return %[[RESULT]]

// -----

// Upper on complex input: the virtual lower input is the conjugate transpose,
// the diagonal is real, and the factor is stored conjugate-transposed.
func.func @cholesky_upper_complex(%a: tensor<2x3x3xcomplex<f32>>) -> tensor<2x3x3xcomplex<f32>> {
  %init = tensor.empty() : tensor<2x3x3xcomplex<f32>>
  %0 = iree_linalg_ext.cholesky lower(false) ins(%a : tensor<2x3x3xcomplex<f32>>) outs(%init : tensor<2x3x3xcomplex<f32>>) -> tensor<2x3x3xcomplex<f32>>
  return %0 : tensor<2x3x3xcomplex<f32>>
}
// CHECK-LABEL: func.func @cholesky_upper_complex(
//  CHECK-SAME:   %[[A:[a-zA-Z0-9_]+]]: tensor<2x3x3xcomplex<f32>>
//       CHECK:   scf.for %[[N:.+]] = {{.+}} iter_args
//       CHECK:     scf.for %[[J:.+]] = {{.+}} iter_args(%[[D:.+]] =
//       CHECK:       %[[AJJ:.+]] = tensor.extract %[[A]][%[[N]], %[[J]], %[[J]]]
//       CHECK:       complex.conj %[[AJJ]]
//       CHECK:       complex.re
//       CHECK:       %[[ROOT:.+]] = math.sqrt
//       CHECK:       %[[DIAG:.+]] = complex.create %[[ROOT]], %{{.+}}
//       CHECK:       %[[CD:.+]] = complex.conj %[[DIAG]]
//       CHECK:       tensor.insert %[[CD]] into %[[D]][%[[N]], %[[J]], %[[J]]]
//       CHECK:       scf.for %[[I:.+]] = {{.+}} iter_args(%[[CUR:.+]] =
//       CHECK:         tensor.extract %[[A]][%[[N]], %[[J]], %[[I]]]
//   CHECK-NOT:         complex.div
//       CHECK:         %[[RE:.+]] = complex.re %[[T:.+]] : complex<f32>
//       CHECK:         %[[QR:.+]] = arith.divf %[[RE]], %[[ROOT]]
//       CHECK:         %[[IM:.+]] = complex.im %[[T]] : complex<f32>
//       CHECK:         %[[QI:.+]] = arith.divf %[[IM]], %[[ROOT]]
//       CHECK:         %[[V:.+]] = complex.create %[[QR]], %[[QI]]
//       CHECK:         %[[CV:.+]] = complex.conj %[[V]]
//       CHECK:         %[[W:.+]] = tensor.insert %[[CV]] into %[[CUR]][%[[N]], %[[J]], %[[I]]]
//       CHECK:         tensor.insert %{{.+}} into %[[W]][%[[N]], %[[I]], %[[J]]]

// -----

// The IREE operation's unit-diagonal contract never reads the stored diagonal.
// CHECK-LABEL: func.func @triangular_solve_unit_diagonal
// CHECK-SAME: %[[A:[^: ]+]]: tensor<2x2xf32>, %[[B:[^: ]+]]: tensor<2x3xf32>
func.func @triangular_solve_unit_diagonal(%a: tensor<2x2xf32>, %b: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %init = tensor.empty() : tensor<2x3xf32>
  %result = iree_linalg_ext.triangular_solve left_side(true) lower(true) unit_diagonal(true) transpose_a(no_transpose)
    ins(%a, %b : tensor<2x2xf32>, tensor<2x3xf32>) outs(%init : tensor<2x3xf32>) -> tensor<2x3xf32>
  return %result : tensor<2x3xf32>
}
// CHECK: scf.for %[[RHS:[^ ]+]] =
// CHECK: scf.for %[[I:[^ ]+]] =
// CHECK: %[[INITIAL:.*]] = tensor.extract %[[B]][%[[I]], %[[RHS]]]
// CHECK: %[[SUM:.*]] = scf.for %[[J:[^ ]+]] = {{.*}} to %[[I]] step {{.*}} iter_args({{.*}} = %[[INITIAL]])
// CHECK: tensor.extract %[[A]][%[[I]], %[[J]]]
// CHECK-NOT: arith.divf
// CHECK-NOT: tensor.extract %[[A]][%[[I]], %[[I]]]
// CHECK: tensor.insert %[[SUM]]

// -----

// Real adjoint transposes the selected triangle without complex arithmetic.
func.func @triangular_solve_upper_adjoint_real(%a: tensor<3x4x4xf32>, %b: tensor<3x4x6xf32>) -> tensor<3x4x6xf32> {
  %init = tensor.empty() : tensor<3x4x6xf32>
  %0 = iree_linalg_ext.triangular_solve left_side(true) lower(false) unit_diagonal(false) transpose_a(adjoint)
         ins(%a, %b : tensor<3x4x4xf32>, tensor<3x4x6xf32>) outs(%init : tensor<3x4x6xf32>) -> tensor<3x4x6xf32>
  return %0 : tensor<3x4x6xf32>
}
// CHECK-LABEL: func.func @triangular_solve_upper_adjoint_real(
//  CHECK-SAME:   %[[A:[a-zA-Z0-9_]+]]: tensor<3x4x4xf32>, %[[B:[a-zA-Z0-9_]+]]: tensor<3x4x6xf32>
//       CHECK:   %[[INIT:.+]] = tensor.empty() : tensor<3x4x6xf32>
//       CHECK:   %[[RESULT:.+]] = scf.for %[[N:.+]] = %{{.+}} to %{{.+}} step %{{.+}} iter_args(%[[D0:.+]] = %[[INIT]])
//       CHECK:     scf.for %[[R:.+]] = %{{.+}} to %{{.+}} step %{{.+}} iter_args(%[[D1:.+]] = %[[D0]])
//       CHECK:       scf.for %[[I:.+]] = %{{.+}} to %{{.+}} step %{{.+}} iter_args(%[[D2:.+]] = %[[D1]])
//       CHECK:         %[[T0:.+]] = tensor.extract %[[B]][%[[N]], %[[I]], %[[R]]]
//       CHECK:         %[[T:.+]] = scf.for %[[J:.+]] = %{{.+}} to %[[I]] step %{{.+}} iter_args(%[[ACC:.+]] = %[[T0]])
//       CHECK:           %[[XJ:.+]] = tensor.extract %[[D2]][%[[N]], %[[J]], %[[R]]]
//       CHECK:           %[[AJI:.+]] = tensor.extract %[[A]][%[[N]], %[[J]], %[[I]]]
//       CHECK:           arith.mulf %[[AJI]], %[[XJ]]
//       CHECK:         %[[AII:.+]] = tensor.extract %[[A]][%[[N]], %[[I]], %[[I]]]
//   CHECK-NOT:         complex.conj
//       CHECK:         %[[XI:.+]] = arith.divf %[[T]], %[[AII]]
//       CHECK:         %[[NEXT:.+]] = tensor.insert %[[XI]] into %[[D2]][%[[N]], %[[I]], %[[R]]]
//       CHECK:         scf.yield %[[NEXT]]
//       CHECK:   return %[[RESULT]]
