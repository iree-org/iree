// RUN: iree-compile --iree-input-type=stablehlo --compile-to=input \
// RUN:   --split-input-file %s | FileCheck %s

// An outfeed waits on its token, the invocation wait and its payload's
// readiness. Its signal is the token result and the invocation completion.

// CHECK:       util.func private @stablehlo_io.outfeed_async(%{{.+}}: !util.buffer, %{{.+}}: !util.list<?>, %{{.+}}: !hal.fence, %{{.+}}: !hal.fence) attributes {iree.abi.stub}
// CHECK-LABEL: util.func public @outfeed(
// CHECK-SAME:    %[[X:[^:]+]]: tensor<2x3xf32>, %[[TOKEN:[^:]+]]: !hal.fence, %[[ENTRY:[^:]+]]: !hal.fence {iree.abi.invocation_wait})
// CHECK-SAME:    -> (!hal.fence, !hal.fence {iree.abi.completion})
// CHECK:         %[[GATED:.+]] = hal.fence.join at([%[[TOKEN]], %[[ENTRY]]])
// CHECK:         %[[READY:.+]] = hal.fence.create
// CHECK:         %[[BARRIER:.+]] = hal.tensor.barrier join(%[[X]] : tensor<2x3xf32>) => %[[READY]] : !hal.fence
// CHECK:         %[[WAIT:.+]] = hal.fence.join at([%[[GATED]], %[[READY]]])
// CHECK:         %[[LIST:.+]] = util.list.create
// CHECK:         %[[VIEW:.+]] = hal.tensor.export %[[BARRIER]] : tensor<2x3xf32> -> !hal.buffer_view
// CHECK:         util.list.set %[[LIST]][%{{.+}}], %[[VIEW]]
// CHECK:         %[[SIGNAL:.+]] = hal.fence.create
// CHECK:         util.call @stablehlo_io.outfeed_async(%{{.+}}, %[[LIST]], %[[WAIT]], %[[SIGNAL]])
// CHECK-NOT:     hal.fence.await
// CHECK:         util.return %[[SIGNAL]], %[[SIGNAL]] : !hal.fence, !hal.fence
func.func public @outfeed(%x: tensor<2x3xf32>, %t: !stablehlo.token) -> !stablehlo.token {
  %done = "stablehlo.outfeed"(%x, %t) {outfeed_config = "out"}
      : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
  return %done : !stablehlo.token
}

// -----

// An infeed returns its views at once, one per result, and each import waits
// on the signal.

// CHECK-LABEL: util.func public @infeed(
// CHECK-SAME:    %[[ENTRY:[^:]+]]: !hal.fence {iree.abi.invocation_wait})
// CHECK-SAME:    -> (tensor<3x5xf32>, tensor<4x2xi32>, !hal.fence {iree.abi.completion})
// CHECK:         %[[SIGNAL:.+]] = hal.fence.create
// CHECK:         %[[LIST:.+]] = util.call @stablehlo_io.infeed_async(%{{.+}}, %[[ENTRY]], %[[SIGNAL]])
// CHECK-NOT:     util.status.check_ok
// CHECK:         %[[V0:.+]] = util.list.get %[[LIST]][%c0] : !util.list<?> -> !hal.buffer_view
// CHECK:         %[[T0:.+]] = hal.tensor.import wait(%[[SIGNAL]]) => %[[V0]] : !hal.buffer_view -> tensor<3x5xf32>
// CHECK:         %[[V1:.+]] = util.list.get %[[LIST]][%c1] : !util.list<?> -> !hal.buffer_view
// CHECK:         %[[T1:.+]] = hal.tensor.import wait(%[[SIGNAL]]) => %[[V1]] : !hal.buffer_view -> tensor<4x2xi32>
// CHECK:         util.return %[[T0]], %[[T1]], %[[SIGNAL]]
func.func public @infeed() -> (tensor<3x5xf32>, tensor<4x2xi32>) {
  %t = stablehlo.create_token : !stablehlo.token
  %in:3 = "stablehlo.infeed"(%t) {infeed_config = "in"}
      : (!stablehlo.token) -> (tensor<3x5xf32>, tensor<4x2xi32>, !stablehlo.token)
  return %in#0, %in#1 : tensor<3x5xf32>, tensor<4x2xi32>
}

// -----

// Host send and recv pass their channel handle and type; the recv waits on
// the send it follows.

// CHECK-DAG:   util.func private @stablehlo_io.send_async(%{{.+}}: i64, %{{.+}}: i64, %{{.+}}: !util.list<?>, %{{.+}}: !hal.fence, %{{.+}}: !hal.fence) attributes {iree.abi.stub}
// CHECK-DAG:   util.func private @stablehlo_io.recv_async(%{{.+}}: i64, %{{.+}}: i64, %{{.+}}: !hal.fence, %{{.+}}: !hal.fence) -> !util.list<?> attributes {iree.abi.stub}
// CHECK-LABEL: util.func public @send_then_recv(
// CHECK:         util.call @stablehlo_io.send_async(%c7_i64, %c2_i64, %{{.+}}, %{{.+}}, %[[SENT:[^)]+]])
// CHECK:         util.call @stablehlo_io.recv_async(%c8_i64, %c3_i64, %[[SENT]], %[[RECEIVED:[^)]+]])
// CHECK:         hal.tensor.import wait(%[[RECEIVED]])
// CHECK:         util.return %{{.+}}, %[[RECEIVED]]
func.func public @send_then_recv(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %t = stablehlo.create_token : !stablehlo.token
  %t1 = "stablehlo.send"(%x, %t) {
    channel_handle = #stablehlo.channel_handle<handle = 7, type = 2>,
    is_host_transfer = true
  } : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
  %r:2 = "stablehlo.recv"(%t1) {
    channel_handle = #stablehlo.channel_handle<handle = 8, type = 3>,
    is_host_transfer = true
  } : (!stablehlo.token) -> (tensor<2x3xf32>, !stablehlo.token)
  return %r#0 : tensor<2x3xf32>
}

// -----

// Token-only transfers with dropped tokens still reach completion. The two
// outfeeds are independent: both are submitted before anything waits.

// CHECK-LABEL: util.func public @dropped(
// CHECK-SAME:    %[[ENTRY:[^:]+]]: !hal.fence {iree.abi.invocation_wait}) -> (!hal.fence {iree.abi.completion})
// CHECK:         %[[FIRST:.+]] = hal.fence.create
// CHECK:         util.call @stablehlo_io.outfeed_async(%{{.+}}, %{{.+}}, %[[ENTRY]], %[[FIRST]])
// CHECK:         %[[SECOND:.+]] = hal.fence.create
// CHECK:         util.call @stablehlo_io.outfeed_async(%{{.+}}, %{{.+}}, %[[ENTRY]], %[[SECOND]])
// CHECK-NOT:     hal.fence.await
// CHECK:         %[[DONE:.+]] = hal.fence.join at([%[[FIRST]], %[[SECOND]]])
// CHECK:         util.return %[[DONE]] : !hal.fence
func.func public @dropped() {
  %t = stablehlo.create_token : !stablehlo.token
  %a = "stablehlo.outfeed"(%t) {outfeed_config = "a"}
      : (!stablehlo.token) -> !stablehlo.token
  %b = "stablehlo.outfeed"(%t) {outfeed_config = "b"}
      : (!stablehlo.token) -> !stablehlo.token
  return
}

// -----

// A transfer in one branch: that branch yields its signal and the other a
// fence that is already reached.

// CHECK-LABEL: util.func public @branch(
// CHECK:         %[[NULL:.+]] = util.null : !hal.fence
// CHECK:         %[[SUMMARY:.+]] = scf.if %{{.+}} -> (!hal.fence) {
// CHECK:           util.call @stablehlo_io.outfeed_async(%{{.+}}, %{{.+}}, %{{.+}}, %[[SIGNAL:[^)]+]])
// CHECK:           scf.yield %[[SIGNAL]] : !hal.fence
// CHECK:         } else {
// CHECK:           scf.yield %[[NULL]] : !hal.fence
// CHECK:         }
// CHECK:         util.return %{{.+}}, %[[SUMMARY]]
func.func public @branch(%p: tensor<i1>, %x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %t = stablehlo.create_token : !stablehlo.token
  %r = "stablehlo.if"(%p) ({
    %done = "stablehlo.outfeed"(%x, %t) {outfeed_config = "then"}
        : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
    stablehlo.return %x : tensor<2x3xf32>
  }, {
    stablehlo.return %x : tensor<2x3xf32>
  }) : (tensor<i1>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// -----

// Independent transfers in a loop. A carried summary that was already reached
// is dropped and this iteration's signal handed on; otherwise the provider
// admits a summary that waits on both. Either way the carried fence holds one
// timepoint, and no queue barrier is issued.

// CHECK-LABEL: util.func public @loop(
// CHECK:         %[[NONE:.+]] = util.null : !hal.fence
// CHECK:         %[[SUMMARY:.+]] = scf.for %{{.+}} iter_args(%[[CARRIED:.+]] = %[[NONE]]) -> (!hal.fence)
// CHECK:           util.call @stablehlo_io.outfeed_async(%{{.+}}, %{{.+}}, %{{.+}}, %[[SIGNAL:[^)]+]])
// CHECK:           %[[IS_NULL:.+]] = util.cmp.eq %[[CARRIED]], %{{.+}} : !hal.fence
// CHECK:           %[[REACHED:.+]] = scf.if %[[IS_NULL]] -> (i1) {
// CHECK:           } else {
// CHECK:             %[[STATUS:.+]] = hal.fence.query<%[[CARRIED]] : !hal.fence> : i32
// CHECK:             arith.cmpi eq, %[[STATUS]], %c0_i32
// CHECK:           %[[NEXT:.+]] = scf.if %[[REACHED]] -> (!hal.fence) {
// CHECK:             scf.yield %[[SIGNAL]] : !hal.fence
// CHECK:           } else {
// CHECK:             %[[JOINED:.+]] = hal.fence.join at([%[[CARRIED]], %[[SIGNAL]]])
// CHECK:             %[[ADMITTED:.+]] = hal.fence.create
// CHECK:             util.call @stablehlo_io.consolidate_async(%[[JOINED]], %[[ADMITTED]]) : (!hal.fence, !hal.fence) -> ()
// CHECK:             scf.yield %[[ADMITTED]] : !hal.fence
// CHECK:           scf.yield %[[NEXT]] : !hal.fence
// CHECK:         util.return %[[SUMMARY]] : !hal.fence
func.func public @loop(%x: tensor<2x3xf32>) {
  %t = stablehlo.create_token : !stablehlo.token
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c4 = stablehlo.constant dense<4> : tensor<i32>
  %w = stablehlo.while(%i = %c0) : tensor<i32>
  cond {
    %lt = stablehlo.compare LT, %i, %c4 : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %lt : tensor<i1>
  } do {
    %done = "stablehlo.outfeed"(%x, %t) {outfeed_config = "each"}
        : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
    %next = stablehlo.add %i, %c1 : tensor<i32>
    stablehlo.return %next : tensor<i32>
  }
  return
}

// -----

// A private helper takes its caller's entry and returns its completion, with
// no ABI markers.

// CHECK-LABEL: util.func private @helper(
// CHECK-SAME:    %[[ENTRY:[^:]+]]: !hal.fence) -> !hal.fence
// CHECK:         util.call @stablehlo_io.outfeed_async(%{{.+}}, %{{.+}}, %[[ENTRY]], %[[SIGNAL:[^)]+]])
// CHECK:         util.return %[[SIGNAL]] : !hal.fence
// CHECK-LABEL: util.func public @caller(
// CHECK-SAME:    %[[CALLER_ENTRY:[^:]+]]: !hal.fence {iree.abi.invocation_wait}) -> (!hal.fence {iree.abi.completion})
// CHECK:         %[[DONE:.+]] = util.call @helper(%[[CALLER_ENTRY]]) : (!hal.fence) -> !hal.fence
// CHECK:         util.return %[[DONE]] : !hal.fence
func.func private @helper() {
  %t = stablehlo.create_token : !stablehlo.token
  %done = "stablehlo.outfeed"(%t) {outfeed_config = "inner"}
      : (!stablehlo.token) -> !stablehlo.token
  return
}
func.func public @caller() {
  call @helper() <no_inline> : () -> ()
  return
}

// -----

// The loop token returns through a branch that joins it with this iteration's
// outfeed. The branch hides the join from the reached check, so the provider
// admits a summary of the token every iteration; the completion summary takes
// the check.

// CHECK-LABEL: util.func public @hidden_branch_join(
// CHECK:         scf.for %{{.+}} iter_args(%[[TOKEN:.+]] = %{{.+}}, %[[CARRIED:.+]] = %{{.+}}) -> (!hal.fence, !hal.fence)
// CHECK:           util.call @stablehlo_io.outfeed_async(%{{.+}}, %{{.+}}, %{{.+}}, %[[SIGNAL:[^)]+]])
// CHECK:           %[[BRANCH:.+]] = scf.if %{{.+}} -> (!hal.fence) {
// CHECK:             hal.fence.join at([%[[TOKEN]], %[[SIGNAL]]])
// CHECK:           %[[NEXT_TOKEN:.+]] = hal.fence.create
// CHECK:           util.call @stablehlo_io.consolidate_async(%[[BRANCH]], %[[NEXT_TOKEN]])
// CHECK:           %[[IS_NULL:.+]] = util.cmp.eq %[[CARRIED]], %{{.+}} : !hal.fence
// CHECK:           %[[REACHED:.+]] = scf.if %[[IS_NULL]] -> (i1) {
// CHECK:           } else {
// CHECK:             %[[STATUS:.+]] = hal.fence.query<%[[CARRIED]] : !hal.fence> : i32
// CHECK:             arith.cmpi eq, %[[STATUS]], %c0_i32
// CHECK:           %[[NEXT:.+]] = scf.if %[[REACHED]] -> (!hal.fence) {
// CHECK:           scf.yield %[[NEXT_TOKEN]], %[[NEXT]] : !hal.fence, !hal.fence
func.func public @hidden_branch_join(%x: tensor<2x3xf32>, %p: tensor<i1>) {
  %t = stablehlo.create_token : !stablehlo.token
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c4 = stablehlo.constant dense<4> : tensor<i32>
  %r:2 = stablehlo.while(%i = %c0, %tok = %t) : tensor<i32>, !stablehlo.token
  cond {
    %lt = stablehlo.compare LT, %i, %c4 : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %lt : tensor<i1>
  } do {
    %o = "stablehlo.outfeed"(%x, %tok) {outfeed_config = "o"}
        : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
    %j = "stablehlo.if"(%p) ({
      %a = stablehlo.after_all %tok, %o : !stablehlo.token
      stablehlo.return %a : !stablehlo.token
    }, {
      stablehlo.return %tok : !stablehlo.token
    }) : (tensor<i1>) -> !stablehlo.token
    %next = stablehlo.add %i, %c1 : tensor<i32>
    stablehlo.return %next, %j : tensor<i32>, !stablehlo.token
  }
  return
}

// -----

// The same in a loop driven by a carried predicate, which becomes scf.while:
// the join in the after region is admitted at its yield.

// CHECK-LABEL: util.func public @hidden_while_join(
// CHECK:         scf.while
// CHECK:         } do {
// CHECK:           %[[BRANCH:.+]] = scf.if %{{.+}} -> (!hal.fence) {
// CHECK:           %[[NEXT_TOKEN:.+]] = hal.fence.create
// CHECK:           util.call @stablehlo_io.consolidate_async(%[[BRANCH]], %[[NEXT_TOKEN]])
// CHECK:           scf.yield %{{.+}}, %[[NEXT_TOKEN]], %{{.+}} :
func.func public @hidden_while_join(%x: tensor<2x3xf32>, %p: tensor<i1>, %more: tensor<i1>) {
  %t = stablehlo.create_token : !stablehlo.token
  %r:2 = stablehlo.while(%go = %more, %tok = %t) : tensor<i1>, !stablehlo.token
  cond {
    stablehlo.return %go : tensor<i1>
  } do {
    %o = "stablehlo.outfeed"(%x, %tok) {outfeed_config = "o"}
        : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
    %j = "stablehlo.if"(%p) ({
      %a = stablehlo.after_all %tok, %o : !stablehlo.token
      stablehlo.return %a : !stablehlo.token
    }, {
      stablehlo.return %tok : !stablehlo.token
    }) : (tensor<i1>) -> !stablehlo.token
    %stop = stablehlo.not %go : tensor<i1>
    stablehlo.return %stop, %j : tensor<i1>, !stablehlo.token
  }
  return
}

// -----

// A helper returns the join of its token and its outfeed; the provider admits
// a summary of the call result.

// CHECK-LABEL: util.func public @hidden_helper_join(
// CHECK:         scf.for %{{.+}} iter_args(%[[TOKEN:.+]] = %{{.+}}, %{{.+}} = %{{.+}}) -> (!hal.fence, !hal.fence)
// CHECK:           %[[JOINED:.+]]:2 = util.call @join_outfeed(%{{.+}}, %[[TOKEN]], %{{.+}})
// CHECK:           %[[NEXT_TOKEN:.+]] = hal.fence.create
// CHECK:           util.call @stablehlo_io.consolidate_async(%[[JOINED]]#0, %[[NEXT_TOKEN]])
// CHECK:           scf.yield %[[NEXT_TOKEN]], %{{.+}} : !hal.fence, !hal.fence
func.func private @join_outfeed(%x: tensor<2x3xf32>, %tok: !stablehlo.token) -> !stablehlo.token {
  %o = "stablehlo.outfeed"(%x, %tok) {outfeed_config = "o"}
      : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
  %a = stablehlo.after_all %tok, %o : !stablehlo.token
  return %a : !stablehlo.token
}
func.func public @hidden_helper_join(%x: tensor<2x3xf32>) {
  %t = stablehlo.create_token : !stablehlo.token
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c4 = stablehlo.constant dense<4> : tensor<i32>
  %r:2 = stablehlo.while(%i = %c0, %tok = %t) : tensor<i32>, !stablehlo.token
  cond {
    %lt = stablehlo.compare LT, %i, %c4 : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %lt : tensor<i1>
  } do {
    %j = func.call @join_outfeed(%x, %tok) <no_inline> : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
    %next = stablehlo.add %i, %c1 : tensor<i32>
    stablehlo.return %next, %j : tensor<i32>, !stablehlo.token
  }
  return
}

// -----

// The loop token is either itself or this iteration's fresh signal: it holds
// one fence either way, so only the completion summary may be admitted.

// CHECK-LABEL: util.func public @branch_passthrough(
// CHECK:         scf.for
// CHECK:           %[[BRANCH:.+]] = arith.select %{{.+}}, %{{.+}}, %{{.+}} : !hal.fence
// CHECK:           util.call @stablehlo_io.consolidate_async
// CHECK-NOT:       util.call @stablehlo_io.consolidate_async
// CHECK:           scf.yield %[[BRANCH]], %{{.+}} : !hal.fence, !hal.fence
func.func public @branch_passthrough(%x: tensor<2x3xf32>, %p: tensor<i1>) {
  %t = stablehlo.create_token : !stablehlo.token
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c4 = stablehlo.constant dense<4> : tensor<i32>
  %r:2 = stablehlo.while(%i = %c0, %tok = %t) : tensor<i32>, !stablehlo.token
  cond {
    %lt = stablehlo.compare LT, %i, %c4 : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %lt : tensor<i1>
  } do {
    %o = "stablehlo.outfeed"(%x, %tok) {outfeed_config = "o"}
        : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
    %j = "stablehlo.if"(%p) ({
      stablehlo.return %o : !stablehlo.token
    }, {
      stablehlo.return %tok : !stablehlo.token
    }) : (tensor<i1>) -> !stablehlo.token
    %next = stablehlo.add %i, %c1 : tensor<i32>
    stablehlo.return %next, %j : tensor<i32>, !stablehlo.token
  }
  return
}

// -----

// Two independent chains per iteration: each root waits on the invocation
// entry, the chained transfer waits on its predecessor's signal alone, and the
// second root does not wait on the first chain.

// CHECK-LABEL: util.func public @independent_chains_in_loop(
// CHECK-SAME:    %[[ENTRY:[^:]+]]: !hal.fence {iree.abi.invocation_wait})
// CHECK:         scf.for
// CHECK:           util.call @stablehlo_io.outfeed_async(%{{.+}}, %{{.+}}, %[[ENTRY]], %[[A:[^)]+]])
// CHECK:           util.call @stablehlo_io.outfeed_async(%{{.+}}, %{{.+}}, %[[A]], %[[A2:[^)]+]])
// CHECK:           util.call @stablehlo_io.outfeed_async(%{{.+}}, %{{.+}}, %[[ENTRY]], %[[B:[^)]+]])
// CHECK:           %[[DONE:.+]] = hal.fence.join at([%[[A2]], %[[B]]])
// CHECK:           scf.if %{{.+}} -> (!hal.fence) {
// CHECK-NEXT:        scf.yield %[[DONE]] : !hal.fence
func.func public @independent_chains_in_loop() {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c4 = stablehlo.constant dense<4> : tensor<i32>
  %w = stablehlo.while(%i = %c0) : tensor<i32>
  cond {
    %lt = stablehlo.compare LT, %i, %c4 : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %lt : tensor<i1>
  } do {
    %ta = stablehlo.create_token : !stablehlo.token
    %a = "stablehlo.outfeed"(%ta) {outfeed_config = "a"}
        : (!stablehlo.token) -> !stablehlo.token
    %a2 = "stablehlo.outfeed"(%a) {outfeed_config = "a2"}
        : (!stablehlo.token) -> !stablehlo.token
    %tb = stablehlo.create_token : !stablehlo.token
    %b = "stablehlo.outfeed"(%tb) {outfeed_config = "b"}
        : (!stablehlo.token) -> !stablehlo.token
    %next = stablehlo.add %i, %c1 : tensor<i32>
    stablehlo.return %next : tensor<i32>
  }
  return
}

// -----

// A helper returns its outfeed's signal, a fresh fence: the loop token is not
// admitted, only the completion summary may be.

// CHECK-LABEL: util.func public @helper_fresh_signal(
// CHECK:         scf.for
// CHECK:           %[[SENT:.+]]:2 = util.call @fresh_outfeed(
// CHECK:           util.call @stablehlo_io.consolidate_async
// CHECK-NOT:       util.call @stablehlo_io.consolidate_async
// CHECK:           scf.yield %[[SENT]]#0, %{{.+}} : !hal.fence, !hal.fence
func.func private @fresh_outfeed(%x: tensor<2x3xf32>, %tok: !stablehlo.token) -> !stablehlo.token {
  %o = "stablehlo.outfeed"(%x, %tok) {outfeed_config = "o"}
      : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
  return %o : !stablehlo.token
}
func.func public @helper_fresh_signal(%x: tensor<2x3xf32>) {
  %t = stablehlo.create_token : !stablehlo.token
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c4 = stablehlo.constant dense<4> : tensor<i32>
  %r:2 = stablehlo.while(%i = %c0, %tok = %t) : tensor<i32>, !stablehlo.token
  cond {
    %lt = stablehlo.compare LT, %i, %c4 : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %lt : tensor<i1>
  } do {
    %j = func.call @fresh_outfeed(%x, %tok) <no_inline> : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
    %next = stablehlo.add %i, %c1 : tensor<i32>
    stablehlo.return %next, %j : tensor<i32>, !stablehlo.token
  }
  return
}

// -----

// A pure multi-block helper can hide a growing join behind a CFG block
// argument. It needs consolidation even though the helper holds no transfers.
func.func private @join_through_cfg(%carried: !stablehlo.token,
                                   %fresh: !stablehlo.token) -> !stablehlo.token {
  %joined = stablehlo.after_all %carried, %fresh : !stablehlo.token
  cf.br ^exit(%joined : !stablehlo.token)
^exit(%result: !stablehlo.token):
  return %result : !stablehlo.token
}
// CHECK-LABEL: util.func public @cfg_helper_join(
// CHECK: scf.for
// CHECK: %[[JOINED:.+]] = util.call @join_through_cfg(
// CHECK: util.call @stablehlo_io.consolidate_async(%[[JOINED]],
func.func public @cfg_helper_join(%x: tensor<2x3xf32>) {
  %t = stablehlo.create_token : !stablehlo.token
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c4 = stablehlo.constant dense<4> : tensor<i32>
  %r:2 = stablehlo.while(%i = %c0, %tok = %t) : tensor<i32>, !stablehlo.token
  cond {
    %lt = stablehlo.compare LT, %i, %c4 : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %lt : tensor<i1>
  } do {
    %fresh = "stablehlo.outfeed"(%x, %tok) {outfeed_config = "cfg"}
        : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
    %joined = func.call @join_through_cfg(%tok, %fresh) <no_inline>
        : (!stablehlo.token, !stablehlo.token) -> !stablehlo.token
    %next = stablehlo.add %i, %c1 : tensor<i32>
    stablehlo.return %next, %joined : tensor<i32>, !stablehlo.token
  }
  return
}
