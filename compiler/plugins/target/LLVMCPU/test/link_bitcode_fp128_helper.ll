; User bitcode with a long-double ABI that conflicts with the x87 helper.
; Regenerate with: llvm-as link_bitcode_fp128_helper.ll -o link_bitcode_fp128_helper.bc
define double @iree_test_fp128_helper(double %x) {
  ret double %x
}

!llvm.module.flags = !{!0}
!0 = !{i32 1, !"long-double-type", !"fp128"}
