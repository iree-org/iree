; User bitcode as Clang emits it for x86-64 code using `long double`.
; Regenerate with: llvm-as link_bitcode_x87_helper.ll -o link_bitcode_x87_helper.bc
define double @iree_test_x87_helper(double %x) {
  %wide = fpext double %x to x86_fp80
  %twice = fadd x86_fp80 %wide, %wide
  %narrow = fptrunc x86_fp80 %twice to double
  ret double %narrow
}

!llvm.module.flags = !{!0}
!0 = !{i32 1, !"long-double-type", !"x86_fp80"}
