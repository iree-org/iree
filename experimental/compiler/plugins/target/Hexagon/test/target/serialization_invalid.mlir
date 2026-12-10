// RUN: not iree-opt --iree-hal-serialize-all-executables %s -o /dev/null 2>&1 | FileCheck %s
// CHECK: failed to create Hexagon target machine from {cpu = "hexagonv79"}

// A serialized target must specify its LLVM triple.
hal.executable public @kernels {
  hal.executable.variant public @hexagon target(<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79"}>) {
    builtin.module {}
  }
}
