// RUN: iree-compile %s --iree-hal-target-backends=cuda -o %t.vmfb
// RUN: iree-run-module --device=cuda --module=%t.vmfb --function=main_batch1 \
// RUN:   --input="1x4x4xi32=-2 3 -2 2 -2 1 0 3 0 3 3 2 1 3 3 -2" \
// RUN:   --input="1x4x4xi32=0 -3 -3 1 -3 2 2 -2 1 -1 3 3 1 0 1 1" \
// RUN:   --expected_output="4x4xi32=[-9 14 8 -12][0 8 11 -1][-4 3 17 5][-8 0 10 2]"
// RUN: iree-run-module --device=cuda --module=%t.vmfb --function=main_batch2 \
// RUN:   --input="2x4x4xi32=-2 3 -2 2 -2 1 0 3 0 3 3 2 1 3 3 -2 1 0 2 -1 3 -2 1 0 -1 2 0 3 2 -3 1 1" \
// RUN:   --input="2x4x4xi32=0 -3 -3 1 -3 2 2 -2 1 -1 3 3 1 0 1 1 2 1 0 -2 -1 3 2 1 1 0 -3 2 -2 1 0 1" \
// RUN:   --expected_output="4x4xi32=[-3 14 2 -11][9 5 4 -7][-14 11 21 12][-2 -6 1 -2]"

func.func @main_batch1(%lhs: tensor<1x?x?xi32>, %rhs: tensor<1x?x?xi32>) -> tensor<?x?xi32> {
  %c0_i32 = arith.constant 0 : i32
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %m = tensor.dim %lhs, %c1 : tensor<1x?x?xi32>
  %n = tensor.dim %rhs, %c2 : tensor<1x?x?xi32>
  %empty = tensor.empty(%m, %n) : tensor<?x?xi32>
  %fill = linalg.fill ins(%c0_i32 : i32) outs(%empty : tensor<?x?xi32>) -> tensor<?x?xi32>
  %result = linalg.batch_reduce_matmul
      ins(%lhs, %rhs : tensor<1x?x?xi32>, tensor<1x?x?xi32>)
      outs(%fill : tensor<?x?xi32>) -> tensor<?x?xi32>
  return %result : tensor<?x?xi32>
}

func.func @main_batch2(%lhs: tensor<2x?x?xi32>, %rhs: tensor<2x?x?xi32>) -> tensor<?x?xi32> {
  %c0_i32 = arith.constant 0 : i32
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %m = tensor.dim %lhs, %c1 : tensor<2x?x?xi32>
  %n = tensor.dim %rhs, %c2 : tensor<2x?x?xi32>
  %empty = tensor.empty(%m, %n) : tensor<?x?xi32>
  %fill = linalg.fill ins(%c0_i32 : i32) outs(%empty : tensor<?x?xi32>) -> tensor<?x?xi32>
  %result = linalg.batch_reduce_matmul
      ins(%lhs, %rhs : tensor<2x?x?xi32>, tensor<2x?x?xi32>)
      outs(%fill : tensor<?x?xi32>) -> tensor<?x?xi32>
  return %result : tensor<?x?xi32>
}
