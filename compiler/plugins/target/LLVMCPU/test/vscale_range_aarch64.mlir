// RUN: iree-compile %s --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-triple=aarch64-none-elf --iree-llvmcpu-target-cpu=generic --iree-llvmcpu-target-cpu-features=+sme --iree-hal-dump-executable-files-to=%t.sme -o /dev/null
// RUN: FileCheck %s --check-prefixes=CHECK,DEFAULT --input-file=%t.sme/module_main_dispatch_0_embedded_elf_arm_64.codegen.ll
// RUN: iree-compile %s --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-triple=aarch64-none-elf --iree-llvmcpu-target-cpu=generic --iree-llvmcpu-target-cpu-features=+sve --iree-hal-dump-executable-files-to=%t.sve -o /dev/null
// RUN: FileCheck %s --check-prefixes=CHECK,DEFAULT --input-file=%t.sve/module_main_dispatch_0_embedded_elf_arm_64.codegen.ll
// RUN: iree-compile %s --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-triple=aarch64-none-elf --iree-llvmcpu-target-cpu=generic --iree-llvmcpu-target-cpu-features=+sme --iree-llvmcpu-vscale-range=4,4 --iree-hal-dump-executable-files-to=%t.explicit -o /dev/null
// RUN: FileCheck %s --check-prefixes=CHECK,EXPLICIT --input-file=%t.explicit/module_main_dispatch_0_embedded_elf_arm_64.codegen.ll
// RUN: iree-compile %s --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-triple=aarch64-none-elf --iree-llvmcpu-target-cpu=generic --iree-llvmcpu-target-cpu-features=+neon --iree-hal-dump-executable-files-to=%t.neon -o /dev/null
// RUN: FileCheck %s --check-prefixes=CHECK,NONE --input-file=%t.neon/module_main_dispatch_0_embedded_elf_arm_64.codegen.ll

// CHECK: define {{.*}} @main_dispatch_0{{.*}} #[[ATTR:[0-9]+]]
// DEFAULT: attributes #[[ATTR]] = {{.*}}vscale_range(1,16)
// EXPLICIT: attributes #[[ATTR]] = {{.*}}vscale_range(4,4)
// NONE-NOT: vscale_range(
func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %empty = tensor.empty() : tensor<4xf32>
  %sum = linalg.generic {
    indexing_maps = [affine_map<(i)->(i)>, affine_map<(i)->(i)>, affine_map<(i)->(i)>],
    iterator_types = ["parallel"]}
    ins(%a, %b : tensor<4xf32>, tensor<4xf32>) outs(%empty : tensor<4xf32>) {
    ^bb0(%x: f32, %y: f32, %unused: f32):
      %r = arith.addf %x, %y : f32
      linalg.yield %r : f32
    } -> tensor<4xf32>
  return %sum : tensor<4xf32>
}
