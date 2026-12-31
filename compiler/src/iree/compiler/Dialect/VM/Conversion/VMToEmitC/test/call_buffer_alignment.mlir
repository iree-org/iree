// RUN: iree-opt --pass-pipeline="builtin.module(vm.module(iree-vm-ordinal-allocation),vm.module(iree-convert-vm-to-emitc))" %s | FileCheck %s
// RUN: iree-opt --pass-pipeline="builtin.module(vm.module(iree-vm-ordinal-allocation),vm.module(iree-convert-vm-to-emitc))" %s | FileCheck %s --check-prefix=NO-FIXED

// The argument and result buffers of an import call have the layout of the
// structs in runtime/src/iree/vm/shims.h, which are not packed: an i64 member
// is aligned to 8 on 64-bit hosts but to 4 on 32-bit x86, so the {i32, i64}
// result struct of hal.device.query.i64 is 16 or 12 bytes. The shim must align
// i64 values with the runtime's IREE_VM_ABI_ALIGNOF_I64 and refs with
// iree_alignof(iree_vm_ref_t), which the target's C compiler evaluates, and
// never with a fixed 8.

// The argument size: the ref, then each i64, each aligned to its own type,
// then the trailing padding to every member alignment.
// CHECK-LABEL: emitc.func private @my_module_call_0rII_iI_import_shim
// CHECK:      %[[A0:.+]] = "emitc.constant"() <{value = #emitc.opaque<"0">}>
// CHECK-NEXT: %[[AL0:.+]] = literal "iree_alignof(iree_vm_ref_t)"
// CHECK-NEXT: %{{.+}} = call_opaque "iree_host_align"(%[[A0]], %[[AL0]])
// CHECK-NEXT: call_opaque "sizeof"() {args = [!emitc.opaque<"iree_vm_ref_t">]}
// CHECK-NEXT: %[[A1:.+]] = add
// CHECK-NEXT: %[[AL1:.+]] = literal "IREE_VM_ABI_ALIGNOF_I64"
// CHECK-NEXT: %{{.+}} = call_opaque "iree_host_align"(%[[A1]], %[[AL1]])
// CHECK-NEXT: call_opaque "sizeof"() {args = [i64]}
// CHECK-NEXT: %[[A2:.+]] = add
// CHECK-NEXT: %[[AL2:.+]] = literal "IREE_VM_ABI_ALIGNOF_I64"
// CHECK-NEXT: %{{.+}} = call_opaque "iree_host_align"(%[[A2]], %[[AL2]])
// CHECK-NEXT: call_opaque "sizeof"() {args = [i64]}
// CHECK-NEXT: %[[A3:.+]] = add
// CHECK-NEXT: %[[AL3:.+]] = literal "iree_alignof(iree_vm_ref_t)"
// CHECK-NEXT: %[[A4:.+]] = call_opaque "iree_host_align"(%[[A3]], %[[AL3]])
// CHECK-NEXT: %[[AL4:.+]] = literal "IREE_VM_ABI_ALIGNOF_I64"
// CHECK-NEXT: %{{.+}} = call_opaque "iree_host_align"(%[[A4]], %[[AL4]])

// The result size: the i32 needs no alignment; the i64 and the total are
// aligned to IREE_VM_ABI_ALIGNOF_I64.
// CHECK-NEXT: %[[R0:.+]] = "emitc.constant"() <{value = #emitc.opaque<"0">}>
// CHECK-NEXT: %[[R0S:.+]] = call_opaque "sizeof"() {args = [i32]}
// CHECK-NEXT: %[[R1:.+]] = add %[[R0]], %[[R0S]]
// CHECK-NEXT: %[[RL1:.+]] = literal "IREE_VM_ABI_ALIGNOF_I64"
// CHECK-NEXT: %{{.+}} = call_opaque "iree_host_align"(%[[R1]], %[[RL1]])
// CHECK-NEXT: call_opaque "sizeof"() {args = [i64]}
// CHECK-NEXT: %[[R2:.+]] = add
// CHECK-NEXT: %[[RL2:.+]] = literal "IREE_VM_ABI_ALIGNOF_I64"
// CHECK-NEXT: %{{.+}} = call_opaque "iree_host_align"(%[[R2]], %[[RL2]])

// No alignment anywhere in the module is a fixed 8.
// NO-FIXED-NOT: literal "8"

vm.module @my_module {
  vm.import private @query(%device : !vm.ref<?>, %category : i64, %key : i64) -> (i32, i64)
  vm.func @call(%arg0 : !vm.ref<?>, %arg1 : i64) -> i64 {
    %0:2 = vm.call @query(%arg0, %arg1, %arg1) : (!vm.ref<?>, i64, i64) -> (i32, i64)
    vm.return %0#1 : i64
  }
}
