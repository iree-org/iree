// RUN: not iree-opt --split-input-file --pass-pipeline="builtin.module(hal.executable(hal.executable.variant(iree-codegen-create-dispatch-config, builtin.module(iree-codegen-reconcile-translation-info, iree-codegen-resolve-workgroup-count-hints), iree-codegen-propagate-dispatch-config, canonicalize, cse)))" \
// RUN:   %s --allow-unregistered-dialect 2>&1 | FileCheck %s

// A workgroup count hint that encloses a vscale op needs the runtime vscale on
// the host. Without --iree-experimental-vscale-value, this is an error instead
// of an assertion.

#pipeline_layout = #hal.pipeline.layout<constants = 1, bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
hal.executable private @resolve_vscale_in_hint {
  hal.executable.variant public @variant target(#hal.executable.target<"", "", {}>) {
    hal.executable.export public @entry_point layout(#pipeline_layout)
        count(%device: !hal.device, %arg0: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg0)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @entry_point() {
        %cst0 = hal.interface.constant.load layout(#pipeline_layout) ordinal(0) : index
        %o0 = iree_tensor_ext.dispatch.workload.ordinal %cst0, 0 : index
        %vscale = vector.vscale
        %c4 = arith.constant 4 : index
        %tile = arith.muli %vscale, %c4 : index
        %wg = arith.ceildivui %o0, %tile : index
        iree_codegen.workgroup_count_hint(%wg, 1, 1)
        return
      }
    }
  }
}

// CHECK: error: 'vector.vscale' op host-side code needs the runtime value of vscale; set --iree-experimental-vscale-value
