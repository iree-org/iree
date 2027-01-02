// RUN: iree-opt --split-input-file --iree-hal-dump-executable-sources %s | FileCheck %s

// Tests dumping executable sources to stdout - it's more common to use files
// but this is much easier to test with lit.

#executable_target_embedded_elf_x86_64 = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64">
#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>

// CHECK: hal.executable public @ex0
hal.executable private @ex0 {
  // We expect local outputs with attributes inlined:
  // CHECK-NEXT: hal.executable.variant {{.+}} target(<"llvm-cpu"
  hal.executable.variant public @embedded_elf_x86_64 target(#executable_target_embedded_elf_x86_64) {
    hal.executable.export public @dispatch0 ordinal(0) layout(#pipeline_layout) count(%device: !hal.device, %arg0: index, %arg1: index, %arg2: index) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %0 = affine.apply affine_map<()[s0] -> (s0 ceildiv 4)>()[%arg0]
      hal.return %0, %c1, %c1 : index, index, index
    } attributes {
      translation_info = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<Default>>
    }
    builtin.module {
      func.func @dispatch0() {
        func.return
      }
    }
  }
}

// CHECK: hal.executable private @ex1
hal.executable private @ex1 {
  hal.executable.variant public @embedded_elf_x86_64 target(#executable_target_embedded_elf_x86_64) {
    hal.executable.export public @dispatch1 ordinal(0) layout(#pipeline_layout) count(%device: !hal.device, %arg0: index, %arg1: index, %arg2: index) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      %0 = affine.apply affine_map<()[s0] -> (s0 ceildiv 4)>()[%arg0]
      hal.return %0, %c1, %c1 : index, index, index
    } attributes {
      translation_info = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<Default>>
    }
    builtin.module {
      func.func @dispatch1() {
        func.return
      }
    }
  }
}

// -----

// Tests that dialect resources referenced by an executable are dumped with it,
// so the dumped source can be compiled or substituted on its own.

#executable_target_embedded_elf_x86_64 = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64">
#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>

// CHECK: hal.executable public @ex_resource
// CHECK: arith.constant dense_resource<dump_resource_i32> : tensor<4xi32>
// CHECK: {-#
// CHECK-NEXT:   dialect_resources: {
// CHECK-NEXT:     builtin: {
// CHECK-NEXT:       dump_resource_i32: "0x0400000001000000020000000300000004000000"
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT: #-}
// The module printed by iree-opt after the dump:
// CHECK: hal.executable private @ex_resource
hal.executable private @ex_resource {
  hal.executable.variant public @embedded_elf_x86_64 target(#executable_target_embedded_elf_x86_64) {
    hal.executable.export public @dispatch ordinal(0) layout(#pipeline_layout) count(%device: !hal.device) -> (index, index, index) {
      %c1 = arith.constant 1 : index
      hal.return %c1, %c1, %c1 : index, index, index
    }
    builtin.module {
      func.func @dispatch() -> tensor<4xi32> {
        %cst = arith.constant dense_resource<dump_resource_i32> : tensor<4xi32>
        func.return %cst : tensor<4xi32>
      }
    }
  }
}

{-#
  dialect_resources: {
    builtin: {
      dump_resource_i32: "0x0400000001000000020000000300000004000000"
    }
  }
#-}
