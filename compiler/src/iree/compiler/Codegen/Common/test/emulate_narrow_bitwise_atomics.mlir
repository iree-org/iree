// RUN: iree-opt --split-input-file --iree-codegen-emulate-narrow-type %s | FileCheck %s --check-prefix=BYTE
// RUN: iree-opt --split-input-file --iree-codegen-emulate-narrow-type='load-store-bitwidth=32' %s | FileCheck %s --check-prefix=WORD

#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>]>
// A byte AND at the end of a word preserves its other three bytes. The return
// value is the old byte, rather than the whole word observed by the atomic.
func.func @atomic_and_high_byte(%mask: i8) -> i8 {
  %buffer = hal.interface.binding.subspan layout(#layout) binding(0) : memref<8xi8>
  %index = arith.constant 3 : index
  %old = memref.atomic_rmw andi %mask, %buffer[%index] : (i8, memref<8xi8>) -> i8
  return %old : i8
}
// BYTE-LABEL: func.func @atomic_and_high_byte(
// BYTE: %[[OLD:.+]] = memref.atomic_rmw andi {{.+}} : (i8, memref<8xi8>) -> i8
// BYTE: return %[[OLD]] : i8
// WORD-LABEL: func.func @atomic_and_high_byte(
// WORD-SAME: %[[MASK:.+]]: i8
// WORD-DAG: %[[SHIFT:.+]] = arith.constant 24 : i32
// WORD-DAG: %[[OUTSIDE:.+]] = arith.constant 16777215 : i32
// WORD-DAG: %[[C0:.+]] = arith.constant 0 : index
// WORD: %[[BUFFER:.+]] = hal.interface.binding.subspan {{.+}} : memref<2xi32>
// WORD: %[[EXTENDED:.+]] = arith.extui %[[MASK]] : i8 to i32
// WORD: %[[ALIGNED:.+]] = arith.shli %[[EXTENDED]], %[[SHIFT]] : i32
// WORD: %[[WORDMASK:.+]] = arith.ori %[[ALIGNED]], %[[OUTSIDE]] : i32
// WORD: %[[OLD:.+]] = memref.atomic_rmw andi %[[WORDMASK]], %[[BUFFER]][%[[C0]]] : (i32, memref<2xi32>) -> i32
// WORD: %[[OLD_ELEMENT:.+]] = arith.shrui %[[OLD]], %[[SHIFT]] : i32
// WORD: %[[RESULT:.+]] = arith.trunci %[[OLD_ELEMENT]] : i32 to i8
// WORD: return %[[RESULT]] : i8

// -----

#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>]>
// Index four selects the low byte of the next word, with zero upper bits in
// the atomic operand so that OR preserves the neighbouring bytes.
func.func @atomic_or_next_word(%value: i8) -> i8 {
  %buffer = hal.interface.binding.subspan layout(#layout) binding(0) : memref<8xi8>
  %index = arith.constant 4 : index
  %old = memref.atomic_rmw ori %value, %buffer[%index] : (i8, memref<8xi8>) -> i8
  return %old : i8
}
// BYTE-LABEL: func.func @atomic_or_next_word(
// BYTE: %[[OLD:.+]] = memref.atomic_rmw ori {{.+}} : (i8, memref<8xi8>) -> i8
// BYTE: return %[[OLD]] : i8
// WORD-LABEL: func.func @atomic_or_next_word(
// WORD-SAME: %[[VALUE:.+]]: i8
// WORD: %[[C1:.+]] = arith.constant 1 : index
// WORD: %[[BUFFER:.+]] = hal.interface.binding.subspan {{.+}} : memref<2xi32>
// WORD: %[[EXTENDED:.+]] = arith.extui %[[VALUE]] : i8 to i32
// WORD: %[[OLD:.+]] = memref.atomic_rmw ori %[[EXTENDED]], %[[BUFFER]][%[[C1]]] : (i32, memref<2xi32>) -> i32
// WORD: %[[RESULT:.+]] = arith.trunci %[[OLD]] : i32 to i8
// WORD: return %[[RESULT]] : i8
