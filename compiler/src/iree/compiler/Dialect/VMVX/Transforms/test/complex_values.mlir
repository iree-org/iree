// RUN: iree-opt --split-input-file --iree-vmvx-conversion --canonicalize %s | FileCheck %s

// Complex values become their real and imaginary components: in memory, in a
// private signature, in loop-carried values and in selects.

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>

func.func private @scale(%value: complex<f32>, %factor: f32) -> complex<f32> {
  %real = complex.re %value : complex<f32>
  %imag = complex.im %value : complex<f32>
  %scaled_real = arith.mulf %real, %factor : f32
  %scaled_imag = arith.mulf %imag, %factor : f32
  %result = complex.create %scaled_real, %scaled_imag : complex<f32>
  return %result : complex<f32>
}

func.func @sum_scaled() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c6 = arith.constant 6 : index
  %two = arith.constant 2.0 : f32
  %zero = complex.constant [0.0 : f32, 0.0 : f32] : complex<f32>
  %input = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<6xcomplex<f32>>
  %output = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : memref<complex<f32>>
  %sum = scf.for %i = %c0 to %c6 step %c1 iter_args(%acc = %zero) -> (complex<f32>) {
    %element = memref.load %input[%i] : memref<6xcomplex<f32>>
    %scaled = func.call @scale(%element, %two) : (complex<f32>, f32) -> complex<f32>
    %acc_real = complex.re %acc : complex<f32>
    %acc_imag = complex.im %acc : complex<f32>
    %add_real = complex.re %scaled : complex<f32>
    %add_imag = complex.im %scaled : complex<f32>
    %real = arith.addf %acc_real, %add_real : f32
    %imag = arith.addf %acc_imag, %add_imag : f32
    %next = complex.create %real, %imag : complex<f32>
    scf.yield %next : complex<f32>
  }
  %workgroup_id_x = hal.interface.workgroup.id[0] : index
  %first = arith.cmpi eq, %workgroup_id_x, %c0 : index
  %chosen = arith.select %first, %sum, %zero : complex<f32>
  memref.store %chosen, %output[] : memref<complex<f32>>
  return
}

// CHECK-LABEL: func.func private @scale(
//  CHECK-SAME:     %[[REAL:[a-z0-9]+]]: f32, %[[IMAG:[a-z0-9]+]]: f32, %[[FACTOR:[a-z0-9]+]]: f32) -> (f32, f32)
//   CHECK-DAG:   %[[SCALED_REAL:.+]] = arith.mulf %[[REAL]], %[[FACTOR]]
//   CHECK-DAG:   %[[SCALED_IMAG:.+]] = arith.mulf %[[IMAG]], %[[FACTOR]]
//       CHECK:   return %[[SCALED_REAL]], %[[SCALED_IMAG]] : f32, f32

// CHECK-LABEL: func.func @sum_scaled(
//   CHECK-DAG:   %[[C4:.+]] = arith.constant 4 : index
//   CHECK-DAG:   %[[C8:.+]] = arith.constant 8 : index
//   CHECK-DAG:   %[[ZERO:.+]] = arith.constant 0.000000e+00 : f32
//       CHECK:   %[[SUM:.+]]:2 = scf.for %[[I:.+]] = {{.+}} iter_args(%[[ACC_REAL:.+]] = %[[ZERO]], %[[ACC_IMAG:.+]] = %[[ZERO]]) -> (f32, f32) {
//       CHECK:     %[[OFFSET:.+]] = arith.muli %[[I]], %[[C8]]
//       CHECK:     %[[IMAG_OFFSET:.+]] = arith.addi %[[OFFSET]], %[[C4]]
//       CHECK:     %[[LOAD_REAL:.+]] = util.buffer.load %{{.+}}[%[[OFFSET]] for %[[C4]]] {{.+}} -> f32
//       CHECK:     %[[LOAD_IMAG:.+]] = util.buffer.load %{{.+}}[%[[IMAG_OFFSET]] for %[[C4]]] {{.+}} -> f32
//       CHECK:     %[[SCALED:.+]]:2 = func.call @scale(%[[LOAD_REAL]], %[[LOAD_IMAG]], %{{.+}}) : (f32, f32, f32) -> (f32, f32)
//       CHECK:     %[[NEXT_REAL:.+]] = arith.addf %[[ACC_REAL]], %[[SCALED]]#0
//       CHECK:     %[[NEXT_IMAG:.+]] = arith.addf %[[ACC_IMAG]], %[[SCALED]]#1
//       CHECK:     scf.yield %[[NEXT_REAL]], %[[NEXT_IMAG]] : f32, f32
//       CHECK:   %[[CHOSEN_REAL:.+]] = arith.select %{{.+}}, %[[SUM]]#0, %[[ZERO]] : f32
//       CHECK:   %[[CHOSEN_IMAG:.+]] = arith.select %{{.+}}, %[[SUM]]#1, %[[ZERO]] : f32
//       CHECK:   util.buffer.store %[[CHOSEN_REAL]], %{{.+}}[%{{.+}} for %[[C4]]]
//       CHECK:   util.buffer.store %[[CHOSEN_IMAG]], %{{.+}}[%[[C4]] for %[[C4]]]
//   CHECK-NOT:   complex.
