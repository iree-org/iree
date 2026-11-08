// RUN: iree-opt --split-input-file --iree-codegen-convert-unsupported-float-to-int-buffers='include-f64=true' --canonicalize %s | FileCheck %s
// RUN: iree-opt --split-input-file --iree-codegen-convert-unsupported-float-to-int-buffers %s | FileCheck %s --check-prefix=DEFAULT

// DEFAULT-LABEL: func.func @scalar_storage
// DEFAULT-SAME: memref<?xf64>
// CHECK-LABEL: func.func @scalar_storage
// CHECK-SAME: %[[SOURCE:[^:]+]]: memref<?xi64>
// CHECK: %[[VALUE:.+]] = memref.load %[[SOURCE]]
// CHECK: memref.store %[[VALUE]]
// The signature itself is converted as well as the load/store.
func.func @scalar_storage(%source: memref<?xf64>, %target: memref<?xf64>, %index: index) {
  %value = memref.load %source[%index] : memref<?xf64>
  memref.store %value, %target[%index] : memref<?xf64>
  return
}

// -----

// CHECK-LABEL: func.func @complex_storage
// CHECK-SAME: memref<?xvector<4xi32>>
// CHECK: memref.load
// CHECK: memref.store
// CHECK-NOT: complex
func.func @complex_storage(%source: memref<?xcomplex<f64>>, %target: memref<?xcomplex<f64>>, %index: index) {
  %value = memref.load %source[%index] : memref<?xcomplex<f64>>
  %real = complex.re %value : complex<f64>
  %imag = complex.im %value : complex<f64>
  %swapped = complex.create %imag, %real : complex<f64>
  memref.store %swapped, %target[%index] : memref<?xcomplex<f64>>
  return
}

// -----

// The complex constant and loop state use the same four words.
// CHECK-LABEL: func.func @complex_loop
// CHECK: arith.constant dense<{{.*}}> : vector<4xi32>
// CHECK: scf.for
// CHECK-SAME: -> (vector<4xi32>)
// CHECK: scf.yield %{{.+}} : vector<4xi32>
// CHECK: memref.store
func.func @complex_loop(%buffer: memref<?xcomplex<f64>>, %n: index) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %init = complex.constant [0.0, -0.0] : complex<f64>
  %result = scf.for %i = %zero to %n step %one iter_args(%current = %init) -> (complex<f64>) {
    %value = memref.load %buffer[%i] : memref<?xcomplex<f64>>
    scf.yield %value : complex<f64>
  }
  memref.store %result, %buffer[%zero] : memref<?xcomplex<f64>>
  return
}


// -----

// Explicit target byte order determines the order of words within each part.
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<"dlti.endianness", "big">>} {
  // CHECK-LABEL: func.func @big_endian_constant
  // CHECK: arith.constant dense<[1072693248, 0, -1073741824, 0]> : vector<4xi32>
  // CHECK: memref.store
  func.func @big_endian_constant(%buffer: memref<1xcomplex<f64>>) {
    %zero = arith.constant 0 : index
    %value = complex.constant [1.0, -2.0] : complex<f64>
    memref.store %value, %buffer[%zero] : memref<1xcomplex<f64>>
    return
  }

  // CHECK-LABEL: func.func @big_endian_create
  // CHECK-SAME: %[[REAL:[^:]+]]: i64, %[[IMAG:[^:]+]]: i64
  // CHECK: %[[REAL_LOW:.+]] = arith.trunci %[[REAL]] : i64 to i32
  // CHECK: %[[REAL_SHIFT:.+]] = arith.shrui %[[REAL]],
  // CHECK: %[[REAL_HIGH:.+]] = arith.trunci %[[REAL_SHIFT]] : i64 to i32
  // CHECK: %[[IMAG_LOW:.+]] = arith.trunci %[[IMAG]] : i64 to i32
  // CHECK: %[[IMAG_SHIFT:.+]] = arith.shrui %[[IMAG]],
  // CHECK: %[[IMAG_HIGH:.+]] = arith.trunci %[[IMAG_SHIFT]] : i64 to i32
  // CHECK: vector.from_elements %[[REAL_HIGH]], %[[REAL_LOW]], %[[IMAG_HIGH]], %[[IMAG_LOW]] : vector<4xi32>
  func.func @big_endian_create(%real: f64, %imag: f64) -> complex<f64> {
    %value = complex.create %real, %imag : complex<f64>
    return %value : complex<f64>
  }

  // CHECK-LABEL: func.func @big_endian_load
  // CHECK: %[[BITS:.+]] = memref.load
  // CHECK: %[[LOW:.+]] = vector.extract %[[BITS]][1] : i32 from vector<4xi32>
  // CHECK: %[[HIGH:.+]] = vector.extract %[[BITS]][0] : i32 from vector<4xi32>
  // CHECK: arith.extui %[[LOW]] : i32 to i64
  // CHECK: arith.extui %[[HIGH]] : i32 to i64
  // CHECK: return %{{.+}} : i64
  func.func @big_endian_load(%buffer: memref<1xcomplex<f64>>) -> f64 {
    %zero = arith.constant 0 : index
    %value = memref.load %buffer[%zero] : memref<1xcomplex<f64>>
    %real = complex.re %value : complex<f64>
    return %real : f64
  }
}
