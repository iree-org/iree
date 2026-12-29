// RUN: iree-opt --split-input-file --verify-diagnostics --iree-codegen-flatten-memref-subspan %s

// Block arguments with a dynamic stride cannot be linearized: expect an error.

func.func @store_block_arg(%buf: memref<2x?xi32>, %v: i32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // expected-error @+2 {{failed to linearize index}}
  // expected-error @+1 {{failed to legalize operation 'memref.store'}}
  memref.store %v, %buf[%c1, %c0] : memref<2x?xi32>
  return
}

// -----

func.func @load_block_arg(%buf: memref<2x?xi32>) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // expected-error @+2 {{failed to linearize index}}
  // expected-error @+1 {{failed to legalize operation 'memref.load'}}
  %v = memref.load %buf[%c1, %c0] : memref<2x?xi32>
  return %v : i32
}

// -----

func.func @loop_carried(%cols: index, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %v = arith.constant 7 : i32
  %a = memref.alloca(%cols) : memref<2x?xi32>
  %result = scf.for %i = %c0 to %n step %c1 iter_args(%buf = %a) -> (memref<2x?xi32>) {
    // expected-error @+2 {{failed to linearize index}}
    // expected-error @+1 {{failed to legalize operation 'memref.store'}}
    memref.store %v, %buf[%c1, %c0] : memref<2x?xi32>
    scf.yield %buf : memref<2x?xi32>
  }
  return
}
