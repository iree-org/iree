// RUN: iree-opt --split-input-file --verify-diagnostics \
// RUN:   --pass-pipeline='builtin.module(iree-stablehlo-to-iree-input)' %s \
// RUN:   | FileCheck %s

// RUN: iree-opt --split-input-file --verify-diagnostics \
// RUN:   --iree-stablehlo-to-iree-input --iree-import-public %s \
// RUN:   | FileCheck %s --check-prefix=UTIL

// A start runs its slice and signals a fence once the result is ready; the
// done waits on that fence and returns the result.
// CHECK-LABEL: func.func private @async_dynamic_slice
// CHECK:   %[[SLICE:.+]] = tensor.extract_slice
// CHECK:   %[[CONTEXT:.+]]:3 = stream.context.resolve
// CHECK:   %[[FENCE:.+]] = hal.fence.create device(%[[CONTEXT]]#0 : !hal.device)
// CHECK:   %[[READY:.+]] = hal.tensor.barrier join(%[[SLICE]] : tensor<2x3xf32>) => %[[FENCE]] : !hal.fence
// CHECK:   %[[STATUS:.+]] = hal.fence.await until([%[[FENCE]]])
// CHECK:   util.status.check_ok %[[STATUS]], "async_done failed"
// CHECK:   return %[[READY]]
func.func private @async_dynamic_slice(%input: tensor<6x4xf32>, %i: tensor<i64>, %j: tensor<i64>) -> tensor<2x3xf32> {
  %future = "stablehlo.async_start"(%input, %i, %j) ({
    ^bb0(%x: tensor<6x4xf32>, %a: tensor<i64>, %b: tensor<i64>):
      %s = "stablehlo.dynamic_slice"(%x, %a, %b) {slice_sizes = array<i64: 2, 3>}
          : (tensor<6x4xf32>, tensor<i64>, tensor<i64>) -> tensor<2x3xf32>
      "stablehlo.return"(%s) : (tensor<2x3xf32>) -> ()
  }) : (tensor<6x4xf32>, tensor<i64>, tensor<i64>) -> !stablehlo.future<tensor<2x3xf32>>
  %out = "stablehlo.async_done"(%future) : (!stablehlo.future<tensor<2x3xf32>>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}

// -----

// A collective keeps its ordinary lowering inside the start.
// CHECK-LABEL: func.func private @async_all_gather
// CHECK:   %[[GATHERED:.+]] = flow.collective.all_gather f32
// CHECK:   hal.tensor.barrier join(%{{.+}} : tensor<4x6xf32>)
// CHECK:   hal.fence.await
func.func private @async_all_gather(%input: tensor<2x6xf32>) -> tensor<4x6xf32> {
  %future = "stablehlo.async_start"(%input) ({
    ^bb0(%x: tensor<2x6xf32>):
      %g = "stablehlo.all_gather"(%x) {
        all_gather_dim = 0 : i64,
        replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
      } : (tensor<2x6xf32>) -> tensor<4x6xf32>
      "stablehlo.return"(%g) : (tensor<4x6xf32>) -> ()
  }) : (tensor<2x6xf32>) -> !stablehlo.future<tensor<4x6xf32>>
  %out = "stablehlo.async_done"(%future) : (!stablehlo.future<tensor<4x6xf32>>) -> tensor<4x6xf32>
  return %out : tensor<4x6xf32>
}

// -----

// The payload is the value the region returns, here the second result of a
// variadic all_reduce.
// CHECK-LABEL: func.func private @async_returns_second_result
// CHECK-SAME:    (%[[A:.+]]: tensor<2x3xf32>, %[[B:.+]]: tensor<4x5xf32>)
// CHECK:   flow.collective.all_reduce sum, f32, %{{.+}}, %[[A]]
// CHECK:   %[[SECOND:.+]] = flow.collective.all_reduce sum, f32, %{{.+}}, %[[B]]
// CHECK:   hal.tensor.barrier join(%[[SECOND]] : tensor<4x5xf32>)
func.func private @async_returns_second_result(%a: tensor<2x3xf32>, %b: tensor<4x5xf32>) -> tensor<4x5xf32> {
  %future = "stablehlo.async_start"(%a, %b) ({
    ^bb0(%x: tensor<2x3xf32>, %y: tensor<4x5xf32>):
      %r:2 = "stablehlo.all_reduce"(%x, %y) ({
        ^bb0(%l: tensor<f32>, %m: tensor<f32>):
          %s = stablehlo.add %l, %m : tensor<f32>
          stablehlo.return %s : tensor<f32>
      }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
          : (tensor<2x3xf32>, tensor<4x5xf32>) -> (tensor<2x3xf32>, tensor<4x5xf32>)
      "stablehlo.return"(%r#1) : (tensor<4x5xf32>) -> ()
  }) : (tensor<2x3xf32>, tensor<4x5xf32>) -> !stablehlo.future<tensor<4x5xf32>>
  %out = "stablehlo.async_done"(%future) : (!stablehlo.future<tensor<4x5xf32>>) -> tensor<4x5xf32>
  return %out : tensor<4x5xf32>
}

// -----

// Starts do not wait: both fences are signalled before the first await.
// CHECK-LABEL: func.func private @two_starts_before_dones
// CHECK:   hal.tensor.barrier
// CHECK:   hal.tensor.barrier
// CHECK:   hal.fence.await
// CHECK:   hal.fence.await
func.func private @two_starts_before_dones(%input: tensor<6x4xf32>) -> (tensor<2x4xf32>, tensor<3x2xf32>) {
  %f0 = "stablehlo.async_start"(%input) ({
    ^bb0(%x: tensor<6x4xf32>):
      %s = "stablehlo.slice"(%x) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 2, 4>, strides = array<i64: 1, 1>}
          : (tensor<6x4xf32>) -> tensor<2x4xf32>
      "stablehlo.return"(%s) : (tensor<2x4xf32>) -> ()
  }) : (tensor<6x4xf32>) -> !stablehlo.future<tensor<2x4xf32>>
  %f1 = "stablehlo.async_start"(%input) ({
    ^bb0(%x: tensor<6x4xf32>):
      %s = "stablehlo.slice"(%x) {start_indices = array<i64: 3, 1>, limit_indices = array<i64: 6, 3>, strides = array<i64: 1, 1>}
          : (tensor<6x4xf32>) -> tensor<3x2xf32>
      "stablehlo.return"(%s) : (tensor<3x2xf32>) -> ()
  }) : (tensor<6x4xf32>) -> !stablehlo.future<tensor<3x2xf32>>
  %o0 = "stablehlo.async_done"(%f0) : (!stablehlo.future<tensor<2x4xf32>>) -> tensor<2x4xf32>
  %o1 = "stablehlo.async_done"(%f1) : (!stablehlo.future<tensor<3x2xf32>>) -> tensor<3x2xf32>
  return %o0, %o1 : tensor<2x4xf32>, tensor<3x2xf32>
}

// -----

// Completion stays observable when nothing reads the result.
// CHECK-LABEL: func.func private @unused_done
// CHECK:   %[[STATUS:.+]] = hal.fence.await
// CHECK:   util.status.check_ok %[[STATUS]]
func.func private @unused_done(%input: tensor<6x4xf32>) {
  %f = "stablehlo.async_start"(%input) ({
    ^bb0(%x: tensor<6x4xf32>):
      %s = "stablehlo.slice"(%x) {start_indices = array<i64: 1, 0>, limit_indices = array<i64: 3, 4>, strides = array<i64: 1, 1>}
          : (tensor<6x4xf32>) -> tensor<2x4xf32>
      "stablehlo.return"(%s) : (tensor<2x4xf32>) -> ()
  }) : (tensor<6x4xf32>) -> !stablehlo.future<tensor<2x4xf32>>
  %o = "stablehlo.async_done"(%f) : (!stablehlo.future<tensor<2x4xf32>>) -> tensor<2x4xf32>
  return
}

// -----

// CHECK-LABEL: func.func private @unsigned_slice
// CHECK:   hal.tensor.barrier join(%{{.+}} : tensor<2x3xi8>)
func.func private @unsigned_slice(%input: tensor<5x3xui8>) -> tensor<2x3xui8> {
  %f = "stablehlo.async_start"(%input) ({
    ^bb0(%x: tensor<5x3xui8>):
      %s = "stablehlo.slice"(%x) {start_indices = array<i64: 2, 0>, limit_indices = array<i64: 4, 3>, strides = array<i64: 1, 1>}
          : (tensor<5x3xui8>) -> tensor<2x3xui8>
      "stablehlo.return"(%s) : (tensor<2x3xui8>) -> ()
  }) : (tensor<5x3xui8>) -> !stablehlo.future<tensor<2x3xui8>>
  %o = "stablehlo.async_done"(%f) : (!stablehlo.future<tensor<2x3xui8>>) -> tensor<2x3xui8>
  return %o : tensor<2x3xui8>
}

// -----

// A dynamic operand of the wrapped op.
// CHECK-LABEL: func.func private @dynamic_operand
// CHECK:   %[[SLICE:.+]] = tensor.extract_slice %{{.+}} : tensor<?x4xf32> to tensor<2x3xf32>
// CHECK:   hal.tensor.barrier join(%[[SLICE]] : tensor<2x3xf32>)
func.func private @dynamic_operand(%input: tensor<?x4xf32>, %i: tensor<i64>, %j: tensor<i64>) -> tensor<2x3xf32> {
  %f = "stablehlo.async_start"(%input, %i, %j) ({
    ^bb0(%x: tensor<?x4xf32>, %a: tensor<i64>, %b: tensor<i64>):
      %s = "stablehlo.dynamic_slice"(%x, %a, %b) {slice_sizes = array<i64: 2, 3>}
          : (tensor<?x4xf32>, tensor<i64>, tensor<i64>) -> tensor<2x3xf32>
      "stablehlo.return"(%s) : (tensor<2x3xf32>) -> ()
  }) : (tensor<?x4xf32>, tensor<i64>, tensor<i64>) -> !stablehlo.future<tensor<2x3xf32>>
  %o = "stablehlo.async_done"(%f) : (!stablehlo.future<tensor<2x3xf32>>) -> tensor<2x3xf32>
  return %o : tensor<2x3xf32>
}

// -----

// expected-error @+1 {{futures cannot cross a public function boundary}}
func.func @public_future_result(%input: tensor<6x4xf32>) -> !stablehlo.future<tensor<2x4xf32>> {
  %f = "stablehlo.async_start"(%input) ({
    ^bb0(%x: tensor<6x4xf32>):
      %s = "stablehlo.slice"(%x) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 2, 4>, strides = array<i64: 1, 1>}
          : (tensor<6x4xf32>) -> tensor<2x4xf32>
      "stablehlo.return"(%s) : (tensor<2x4xf32>) -> ()
  }) : (tensor<6x4xf32>) -> !stablehlo.future<tensor<2x4xf32>>
  return %f : !stablehlo.future<tensor<2x4xf32>>
}

// -----

// A future passed to a private helper travels as its payload and fence.
// CHECK-LABEL: func.func private @future_through_helper
// CHECK:   %[[READY:.+]] = hal.tensor.barrier join(%{{.+}} : tensor<2x4xf32>) => %[[FENCE:.+]] : !hal.fence
// CHECK:   call @finish(%[[READY]], %[[FENCE]]) : (tensor<2x4xf32>, !hal.fence) -> tensor<2x4xf32>
// CHECK-LABEL: func.func private @finish
// CHECK-SAME:    (%[[PAYLOAD:.+]]: tensor<2x4xf32>, %[[WAIT:.+]]: !hal.fence)
// CHECK:   hal.fence.await until([%[[WAIT]]])
// CHECK:   return %[[PAYLOAD]]
func.func private @future_through_helper(%input: tensor<6x4xf32>) -> tensor<2x4xf32> {
  %f = "stablehlo.async_start"(%input) ({
    ^bb0(%x: tensor<6x4xf32>):
      %s = "stablehlo.slice"(%x) {start_indices = array<i64: 4, 0>, limit_indices = array<i64: 6, 4>, strides = array<i64: 1, 1>}
          : (tensor<6x4xf32>) -> tensor<2x4xf32>
      "stablehlo.return"(%s) : (tensor<2x4xf32>) -> ()
  }) : (tensor<6x4xf32>) -> !stablehlo.future<tensor<2x4xf32>>
  %o = func.call @finish(%f) : (!stablehlo.future<tensor<2x4xf32>>) -> tensor<2x4xf32>
  return %o : tensor<2x4xf32>
}
func.func private @finish(%f: !stablehlo.future<tensor<2x4xf32>>) -> tensor<2x4xf32> {
  %o = "stablehlo.async_done"(%f) : (!stablehlo.future<tensor<2x4xf32>>) -> tensor<2x4xf32>
  return %o : tensor<2x4xf32>
}

// -----

// A branch choosing between two futures yields both parts of the chosen one.
// CHECK-LABEL: func.func private @future_through_if
// CHECK:   %[[CHOSEN:.+]]:2 = scf.if %{{.+}} -> (tensor<2x4xf32>, !hal.fence)
// CHECK:   hal.fence.await until([%[[CHOSEN]]#1])
// CHECK:   return %[[CHOSEN]]#0
func.func private @future_through_if(%input: tensor<6x4xf32>, %pred: i1) -> tensor<2x4xf32> {
  %f0 = "stablehlo.async_start"(%input) ({
    ^bb0(%x: tensor<6x4xf32>):
      %s = "stablehlo.slice"(%x) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 2, 4>, strides = array<i64: 1, 1>}
          : (tensor<6x4xf32>) -> tensor<2x4xf32>
      "stablehlo.return"(%s) : (tensor<2x4xf32>) -> ()
  }) : (tensor<6x4xf32>) -> !stablehlo.future<tensor<2x4xf32>>
  %f1 = "stablehlo.async_start"(%input) ({
    ^bb0(%x: tensor<6x4xf32>):
      %s = "stablehlo.slice"(%x) {start_indices = array<i64: 2, 0>, limit_indices = array<i64: 4, 4>, strides = array<i64: 1, 1>}
          : (tensor<6x4xf32>) -> tensor<2x4xf32>
      "stablehlo.return"(%s) : (tensor<2x4xf32>) -> ()
  }) : (tensor<6x4xf32>) -> !stablehlo.future<tensor<2x4xf32>>
  %f = scf.if %pred -> (!stablehlo.future<tensor<2x4xf32>>) {
    scf.yield %f0 : !stablehlo.future<tensor<2x4xf32>>
  } else {
    scf.yield %f1 : !stablehlo.future<tensor<2x4xf32>>
  }
  %o = "stablehlo.async_done"(%f) : (!stablehlo.future<tensor<2x4xf32>>) -> tensor<2x4xf32>
  return %o : tensor<2x4xf32>
}

// -----

// A future carried around a loop keeps both parts as loop values.
// CHECK-LABEL: func.func private @future_through_while
// CHECK:   %[[LOOP:.+]]:3 = scf.while (%{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}) : (i32, tensor<2x4xf32>, !hal.fence)
// CHECK:   hal.fence.await until([%[[LOOP]]#2])
// CHECK:   return %[[LOOP]]#1
func.func private @future_through_while(%input: tensor<6x4xf32>, %n: i32) -> tensor<2x4xf32> {
  %f = "stablehlo.async_start"(%input) ({
    ^bb0(%x: tensor<6x4xf32>):
      %s = "stablehlo.slice"(%x) {start_indices = array<i64: 1, 0>, limit_indices = array<i64: 3, 4>, strides = array<i64: 1, 1>}
          : (tensor<6x4xf32>) -> tensor<2x4xf32>
      "stablehlo.return"(%s) : (tensor<2x4xf32>) -> ()
  }) : (tensor<6x4xf32>) -> !stablehlo.future<tensor<2x4xf32>>
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %loop:2 = scf.while (%i = %c0, %carried = %f) : (i32, !stablehlo.future<tensor<2x4xf32>>) -> (i32, !stablehlo.future<tensor<2x4xf32>>) {
    %more = arith.cmpi slt, %i, %n : i32
    scf.condition(%more) %i, %carried : i32, !stablehlo.future<tensor<2x4xf32>>
  } do {
  ^bb0(%i: i32, %carried: !stablehlo.future<tensor<2x4xf32>>):
    %next = arith.addi %i, %c1 : i32
    scf.yield %next, %carried : i32, !stablehlo.future<tensor<2x4xf32>>
  }
  %o = "stablehlo.async_done"(%loop#1) : (!stablehlo.future<tensor<2x4xf32>>) -> tensor<2x4xf32>
  return %o : tensor<2x4xf32>
}

// -----

// Canonicalisation turns a two-future scf.if into a select; each part of the
// future is selected.
// CHECK-LABEL: func.func private @future_through_select
// CHECK:   %[[P0:.+]] = hal.tensor.barrier join(%{{.+}} : tensor<2x4xf32>) => %[[F0:.+]] : !hal.fence
// CHECK:   %[[P1:.+]] = hal.tensor.barrier join(%{{.+}} : tensor<2x4xf32>) => %[[F1:.+]] : !hal.fence
// CHECK:   %[[P:.+]] = arith.select %{{.+}}, %[[P0]], %[[P1]] : tensor<2x4xf32>
// CHECK:   %[[F:.+]] = arith.select %{{.+}}, %[[F0]], %[[F1]] : !hal.fence
// CHECK:   hal.fence.await until([%[[F]]])
// CHECK:   return %[[P]]
func.func private @future_through_select(%input: tensor<6x4xf32>, %pred: i1) -> tensor<2x4xf32> {
  %f0 = "stablehlo.async_start"(%input) ({
    ^bb0(%x: tensor<6x4xf32>):
      %s = "stablehlo.slice"(%x) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 2, 4>, strides = array<i64: 1, 1>}
          : (tensor<6x4xf32>) -> tensor<2x4xf32>
      "stablehlo.return"(%s) : (tensor<2x4xf32>) -> ()
  }) : (tensor<6x4xf32>) -> !stablehlo.future<tensor<2x4xf32>>
  %f1 = "stablehlo.async_start"(%input) ({
    ^bb0(%x: tensor<6x4xf32>):
      %s = "stablehlo.slice"(%x) {start_indices = array<i64: 4, 0>, limit_indices = array<i64: 6, 4>, strides = array<i64: 1, 1>}
          : (tensor<6x4xf32>) -> tensor<2x4xf32>
      "stablehlo.return"(%s) : (tensor<2x4xf32>) -> ()
  }) : (tensor<6x4xf32>) -> !stablehlo.future<tensor<2x4xf32>>
  %f = arith.select %pred, %f0, %f1 : !stablehlo.future<tensor<2x4xf32>>
  %o = "stablehlo.async_done"(%f) : (!stablehlo.future<tensor<2x4xf32>>) -> tensor<2x4xf32>
  return %o : tensor<2x4xf32>
}

// -----

// A future passed to a block through cf.cond_br.
// CHECK-LABEL: func.func private @future_through_cond_br
// CHECK:   cf.cond_br %{{.+}}, ^bb1(%{{.+}}, %{{.+}} : tensor<2x4xf32>, !hal.fence), ^bb1(%{{.+}}, %{{.+}} : tensor<2x4xf32>, !hal.fence)
// CHECK: ^bb1(%[[P:.+]]: tensor<2x4xf32>, %[[F:.+]]: !hal.fence):
// CHECK:   hal.fence.await until([%[[F]]])
// CHECK:   return %[[P]]
func.func private @future_through_cond_br(%input: tensor<6x4xf32>, %pred: i1) -> tensor<2x4xf32> {
  %f0 = "stablehlo.async_start"(%input) ({
    ^bb0(%x: tensor<6x4xf32>):
      %s = "stablehlo.slice"(%x) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 2, 4>, strides = array<i64: 1, 1>}
          : (tensor<6x4xf32>) -> tensor<2x4xf32>
      "stablehlo.return"(%s) : (tensor<2x4xf32>) -> ()
  }) : (tensor<6x4xf32>) -> !stablehlo.future<tensor<2x4xf32>>
  %f1 = "stablehlo.async_start"(%input) ({
    ^bb0(%x: tensor<6x4xf32>):
      %s = "stablehlo.slice"(%x) {start_indices = array<i64: 2, 0>, limit_indices = array<i64: 4, 4>, strides = array<i64: 1, 1>}
          : (tensor<6x4xf32>) -> tensor<2x4xf32>
      "stablehlo.return"(%s) : (tensor<2x4xf32>) -> ()
  }) : (tensor<6x4xf32>) -> !stablehlo.future<tensor<2x4xf32>>
  cf.cond_br %pred, ^bb1(%f0 : !stablehlo.future<tensor<2x4xf32>>), ^bb1(%f1 : !stablehlo.future<tensor<2x4xf32>>)
^bb1(%f: !stablehlo.future<tensor<2x4xf32>>):
  %o = "stablehlo.async_done"(%f) : (!stablehlo.future<tensor<2x4xf32>>) -> tensor<2x4xf32>
  return %o : tensor<2x4xf32>
}

// -----

// Argument and result attributes stay with their values when a future
// expands before them.
// CHECK-LABEL: func.func private @attributes_after_future
// CHECK-SAME:    (%{{.+}}: tensor<2x4xf32>, %{{.+}}: !hal.fence, %{{.+}}: tensor<3x5xf32> {test.keep = 1 : i32})
// CHECK-SAME:    -> (tensor<2x4xf32>, tensor<3x5xf32> {test.keep = 2 : i32})
func.func private @attributes_after_future(%f: !stablehlo.future<tensor<2x4xf32>>, %x: tensor<3x5xf32> {test.keep = 1 : i32}) -> (tensor<2x4xf32>, tensor<3x5xf32> {test.keep = 2 : i32}) {
  %o = "stablehlo.async_done"(%f) : (!stablehlo.future<tensor<2x4xf32>>) -> tensor<2x4xf32>
  return %o, %x : tensor<2x4xf32>, tensor<3x5xf32>
}

// -----

// An import has no future ABI either.
// expected-error @+1 {{futures cannot cross a public function boundary}}
func.func private @import_with_future(!stablehlo.future<tensor<2x4xf32>>) -> tensor<2x4xf32>

// -----

// expected-error @+1 {{futures cannot cross a public function boundary}}
func.func @public_future_argument(%f: !stablehlo.future<tensor<2x4xf32>>) -> tensor<2x4xf32> {
  %o = "stablehlo.async_done"(%f) : (!stablehlo.future<tensor<2x4xf32>>) -> tensor<2x4xf32>
  return %o : tensor<2x4xf32>
}

// -----

// A start inside a function placed on a device resolves that device.
// CHECK-LABEL: func.func private @async_slice_placed
// CHECK:   stream.context.resolve on(#hal.device.affinity<@device_b>)
util.global private @device_b : !hal.device
func.func private @async_slice_placed(%input: tensor<6x4xf32>, %i: tensor<i64>, %j: tensor<i64>) -> tensor<2x3xf32>
    attributes {stream.affinity = #hal.device.affinity<@device_b>} {
  %future = "stablehlo.async_start"(%input, %i, %j) ({
    ^bb0(%x: tensor<6x4xf32>, %a: tensor<i64>, %b: tensor<i64>):
      %s = "stablehlo.dynamic_slice"(%x, %a, %b) {slice_sizes = array<i64: 2, 3>}
          : (tensor<6x4xf32>, tensor<i64>, tensor<i64>) -> tensor<2x3xf32>
      "stablehlo.return"(%s) : (tensor<2x3xf32>) -> ()
  }) : (tensor<6x4xf32>, tensor<i64>, tensor<i64>) -> !stablehlo.future<tensor<2x3xf32>>
  %out = "stablehlo.async_done"(%future) : (!stablehlo.future<tensor<2x3xf32>>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}

// -----

// A placement promise names the device the start resolves.
// CHECK-LABEL: func.func private @async_slice_promised
// CHECK:   stream.context.resolve on(#hal.device.promise<@device_c>)
util.global private @device_c : !hal.device
func.func private @async_slice_promised(%input: tensor<6x4xf32>, %i: tensor<i64>, %j: tensor<i64>) -> tensor<2x3xf32>
    attributes {stream.affinity = #hal.device.promise<@device_c>} {
  %future = "stablehlo.async_start"(%input, %i, %j) ({
    ^bb0(%x: tensor<6x4xf32>, %a: tensor<i64>, %b: tensor<i64>):
      %s = "stablehlo.dynamic_slice"(%x, %a, %b) {slice_sizes = array<i64: 2, 3>}
          : (tensor<6x4xf32>, tensor<i64>, tensor<i64>) -> tensor<2x3xf32>
      "stablehlo.return"(%s) : (tensor<2x3xf32>) -> ()
  }) : (tensor<6x4xf32>, tensor<i64>, tensor<i64>) -> !stablehlo.future<tensor<2x3xf32>>
  %out = "stablehlo.async_done"(%future) : (!stablehlo.future<tensor<2x3xf32>>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}

// -----

// Both function and call metadata refer to the tensor after the expanded
// future. The payload and fence receive no metadata from that future slot.
// CHECK-LABEL: func.func private @future_metadata_callee
// CHECK-SAME: tensor<2x4xf32>, %{{.+}}: !hal.fence, %{{.+}}: tensor<3x5xf32> {iree.abi.output = 2 : index}
// CHECK-SAME: -> (tensor<2x4xf32>, !hal.fence, tensor<3x5xf32> {iree.abi.tied = 2 : i64})
// UTIL-LABEL: util.func private @future_metadata_callee
// UTIL-SAME: {iree.abi.tied = 2 : i64}
func.func private @future_metadata_callee(%f: !stablehlo.future<tensor<2x4xf32>>, %x: tensor<3x5xf32> {iree.abi.output = 1 : index}) -> (!stablehlo.future<tensor<2x4xf32>>, tensor<3x5xf32> {iree.abi.tied = 1 : i64}) {
  return %f, %x : !stablehlo.future<tensor<2x4xf32>>, tensor<3x5xf32>
}
// CHECK-LABEL: func.func private @future_metadata_caller
// CHECK: call @future_metadata_callee
// CHECK-SAME: <arg_attrs = [{}, {}, {iree.abi.output = 2 : index, test.keep = 1 : i32}], res_attrs = [{}, {}, {iree.abi.tied = 2 : i64}], no_inline>
// CHECK-SAME: {iree.abi.tied_operands = [-1 : index, -1 : index, 2 : index], test.marker = "kept"}
// UTIL-LABEL: util.func private @future_metadata_caller
// UTIL-SAME: %[[X:[^:]+]]: tensor<3x5xf32>
// UTIL: util.call @future_metadata_callee
// UTIL-SAME: -> (tensor<2x4xf32>, !hal.fence, %[[X]])
func.func private @future_metadata_caller(%f: !stablehlo.future<tensor<2x4xf32>>, %x: tensor<3x5xf32>) -> tensor<3x5xf32> {
  %r:2 = "func.call"(%f, %x) <{callee = @future_metadata_callee, no_inline, arg_attrs = [{}, {iree.abi.output = 1 : index, test.keep = 1 : i32}], res_attrs = [{}, {iree.abi.tied = 1 : i64}]}> {iree.abi.tied_operands = [-1 : index, 1 : index], test.marker = "kept"} : (!stablehlo.future<tensor<2x4xf32>>, tensor<3x5xf32>) -> (!stablehlo.future<tensor<2x4xf32>>, tensor<3x5xf32>)
  return %r#1 : tensor<3x5xf32>
}

// -----

// Future slots have no public or scalar-slot metadata contract.
// expected-error @+1 {{attributes on an expanded signature slot are unsupported}}
func.func private @future_slot_attributes(%f: !stablehlo.future<tensor<2x4xf32>> {test.keep = 1 : i32}) -> tensor<2x4xf32> {
  %r = "stablehlo.async_done"(%f) : (!stablehlo.future<tensor<2x4xf32>>) -> tensor<2x4xf32>
  return %r : tensor<2x4xf32>
}

// -----

// expected-error @+1 {{'iree.abi.tied' cannot refer to an expanded signature slot}}
func.func private @tie_into_future(%f: !stablehlo.future<tensor<2x4xf32>>, %x: tensor<2x4xf32>) -> (tensor<2x4xf32> {iree.abi.tied = 0 : i64}) {
  return %x : tensor<2x4xf32>
}

// -----

// A tensor payload can need signedness conversion when the start is lowered.
// CHECK-LABEL: func.func private @unsigned_async_payload
// CHECK-SAME: tensor<4xi32> {iree.abi.encoding = tensor<4xui32>}
// CHECK: tensor.extract_slice
// CHECK: hal.tensor.barrier join(%{{.+}} : tensor<2xi32>)
// CHECK: hal.fence.await
func.func private @unsigned_async_payload(%input: tensor<4xui32>) -> tensor<2xui32> {
  %future = "stablehlo.async_start"(%input) ({
  ^bb0(%x: tensor<4xui32>):
    %slice = "stablehlo.slice"(%x) {start_indices = array<i64: 0>, limit_indices = array<i64: 2>, strides = array<i64: 1>} : (tensor<4xui32>) -> tensor<2xui32>
    "stablehlo.return"(%slice) : (tensor<2xui32>) -> ()
  }) : (tensor<4xui32>) -> !stablehlo.future<tensor<2xui32>>
  %out = "stablehlo.async_done"(%future) : (!stablehlo.future<tensor<2xui32>>) -> tensor<2xui32>
  return %out : tensor<2xui32>
}

// -----

// An index that fits before expansion may not fit its attribute afterwards.
func.func private @narrow_tie_callee(%f: !stablehlo.future<tensor<2xf32>>, %x: tensor<3xf32>) -> tensor<3xf32> {
  return %x : tensor<3xf32>
}
func.func private @narrow_tie_caller(%f: !stablehlo.future<tensor<2xf32>>, %x: tensor<3xf32>) -> tensor<3xf32> {
  // expected-error @+1 {{remapped 'iree.abi.tied_operands' index does not fit its attribute type}}
  %r = "func.call"(%f, %x) <{callee = @narrow_tie_callee}> {iree.abi.tied_operands = [1 : i2]} : (!stablehlo.future<tensor<2xf32>>, tensor<3xf32>) -> tensor<3xf32>
  return %r : tensor<3xf32>
}

// -----

// Completion threading appends a token to a call before future expansion.
// Existing slot metadata and ties must survive both signature changes.
// CHECK-LABEL: func.func private @effectful_future_callee
// CHECK-SAME: tensor<3x5xf32> {iree.abi.output = 2 : index}
// CHECK-SAME: tensor<3x5xf32> {iree.abi.tied = 2 : i64}, !hal.fence)
func.func private @effectful_future_callee(%f: !stablehlo.future<tensor<2x4xf32>>, %x: tensor<3x5xf32> {iree.abi.output = 1 : index}) -> (!stablehlo.future<tensor<2x4xf32>>, tensor<3x5xf32> {iree.abi.tied = 1 : i64}) {
  %t = stablehlo.create_token : !stablehlo.token
  %done = "stablehlo.outfeed"(%x, %t) {outfeed_config = ""} : (tensor<3x5xf32>, !stablehlo.token) -> !stablehlo.token
  return %f, %x : !stablehlo.future<tensor<2x4xf32>>, tensor<3x5xf32>
}
// CHECK-LABEL: func.func private @effectful_future_caller
// CHECK: call @effectful_future_callee
// CHECK-SAME: <arg_attrs = [{}, {}, {iree.abi.output = 2 : index, test.keep = 1 : i32}, {}], res_attrs = [{}, {}, {iree.abi.tied = 2 : i64}, {}], no_inline>
// CHECK-SAME: {iree.abi.tied_operands = [-1 : index, -1 : index, 2 : index, -1 : index], test.marker = "kept"}
// UTIL-LABEL: util.func private @effectful_future_caller
// UTIL-SAME: %[[EFFECT_X:[^:]+]]: tensor<3x5xf32>
// UTIL: util.call @effectful_future_callee
// UTIL-SAME: -> (tensor<2x4xf32>, !hal.fence, %[[EFFECT_X]], !hal.fence)
func.func private @effectful_future_caller(%f: !stablehlo.future<tensor<2x4xf32>>, %x: tensor<3x5xf32>) -> tensor<3x5xf32> {
  %r:2 = "func.call"(%f, %x) <{callee = @effectful_future_callee, no_inline, arg_attrs = [{}, {iree.abi.output = 1 : index, test.keep = 1 : i32}], res_attrs = [{}, {iree.abi.tied = 1 : i64}]}> {iree.abi.tied_operands = [-1 : index, 1 : index], test.marker = "kept"} : (!stablehlo.future<tensor<2x4xf32>>, tensor<3x5xf32>) -> (!stablehlo.future<tensor<2x4xf32>>, tensor<3x5xf32>)
  return %r#1 : tensor<3x5xf32>
}
