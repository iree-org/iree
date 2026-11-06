// REQUIRES: iree_native_alias_plugin
// RUN: iree-compile --iree-load-plugin=%iree_test_native_alias_plugin \
// RUN:   --iree-plugin=stablehlo_native_alias_test --iree-input-type=stablehlo \
// RUN:   --compile-to=input %s | FileCheck %s
// RUN: not iree-compile --iree-load-plugin=%iree_test_native_alias_plugin \
// RUN:   --iree-input-type=stablehlo --compile-to=input %s -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=INACTIVE
// RUN: not iree-compile --iree-plugin=stablehlo_native_alias_test \
// RUN:   --iree-input-type=stablehlo --compile-to=input %s -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=UNLOADED

// Original StableHLO: custom calls that alias the [1, 1] payload of a nested
// tuple/token carrier inside if, case and while. The test plugin lowers them
// to native_alias coarse-fence calls; tests/e2e/native_bindings runs them.

// INACTIVE: custom call 'test.native_alias.produce' has unresolved output_operand_aliases
// UNLOADED: stablehlo_native_alias_test

// CHECK-DAG: util.func private @native_alias.produce(%{{.+}}: tensor<1x4xi32>) -> (%{{.+}} {iree.abi.tied = 0 : i64}) attributes {{.*}}coarse-fences
// CHECK-DAG: util.func private @native_alias.mutate(%{{.+}}: tensor<1x4xi32>) -> (%{{.+}} {iree.abi.tied = 0 : i64}) attributes {{.*}}coarse-fences
// CHECK-DAG: util.func private @native_alias.mark(%{{.+}}: i32) attributes {iree.abi.model = "coarse-fences"}
// CHECK-LABEL: util.func public @run_if(
// CHECK: scf.if
// CHECK: %[[P0:.+]] = util.call @native_alias.produce(%arg0)
// CHECK: util.call @native_alias.mutate(%[[P0]])
// CHECK: util.call @native_alias.mark(
// CHECK: } else {
// CHECK: %[[P1:.+]] = util.call @native_alias.produce(%arg0)
// CHECK: util.call @native_alias.mutate(%[[P1]])
// CHECK: util.call @native_alias.mark(
// CHECK-LABEL: util.func public @run_case(
// CHECK-COUNT-3: util.call @native_alias.mutate(
// CHECK-NOT: util.call @native_alias.mutate(
// CHECK-LABEL: util.func public @run_while(
// CHECK: scf.for
// CHECK: %[[P2:.+]] = util.call @native_alias.produce(
// CHECK: util.call @native_alias.mutate(%[[P2]])
// CHECK: util.call @native_alias.mark(
// CHECK-NOT: stablehlo.custom_call

!inner = tuple<!stablehlo.token, tensor<1x4xi32>, tuple<>>
!packed = tuple<tensor<2x3xi32>, !inner>

func.func public @run_if(%input: tensor<1x4xi32>, %readonly: tensor<2x3xi32>, %selector: tensor<i32>)
    -> (tensor<1x4xi32>, tensor<2x3xi32>, tensor<1x4xi32>) {
  %zero = stablehlo.constant dense<0> : tensor<i32>
  %predicate = stablehlo.compare NE, %selector, %zero : (tensor<i32>, tensor<i32>) -> tensor<i1>
  %token = stablehlo.create_token : !stablehlo.token
  %out_token, %result = "stablehlo.if"(%predicate) ({
    %ae0 = stablehlo.tuple : tuple<>
    %ai0 = stablehlo.tuple %token, %input, %ae0 : !inner
    %ap0 = stablehlo.tuple %readonly, %ai0 : !packed
    %ac0 = stablehlo.custom_call @test.native_alias.produce(%ap0) {
      api_version = 4 : i32, backend_config = {}, has_side_effect = true,
      output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [1, 1], operand_index = 0,
            operand_tuple_indices = [1, 1]>]
    } : (!packed) -> !packed
    %ar0 = stablehlo.get_tuple_element %ac0[1] : (!packed) -> !inner
    %aqt = stablehlo.get_tuple_element %ar0[0] : (!inner) -> !stablehlo.token
    %aqv = stablehlo.get_tuple_element %ar0[1] : (!inner) -> tensor<1x4xi32>
    %ae1 = stablehlo.tuple : tuple<>
    %ai1 = stablehlo.tuple %aqt, %aqv, %ae1 : !inner
    %ap1 = stablehlo.tuple %readonly, %ai1 : !packed
    %ac1 = stablehlo.custom_call @test.native_alias.mutate(%ap1) {
      api_version = 4 : i32, backend_config = {}, has_side_effect = true,
      output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [1, 1], operand_index = 0,
            operand_tuple_indices = [1, 1]>]
    } : (!packed) -> !packed
    %ar1 = stablehlo.get_tuple_element %ac1[1] : (!packed) -> !inner
    %at = stablehlo.get_tuple_element %ar1[0] : (!inner) -> !stablehlo.token
    %av = stablehlo.get_tuple_element %ar1[1] : (!inner) -> tensor<1x4xi32>
    %atag = stablehlo.constant dense<1> : tensor<i32>
    stablehlo.custom_call @test.native_alias.mark(%atag) {
      api_version = 4 : i32, backend_config = {}, has_side_effect = true
    } : (tensor<i32>) -> ()
    stablehlo.return %at, %av : !stablehlo.token, tensor<1x4xi32>
  }, {
    %be0 = stablehlo.tuple : tuple<>
    %bi0 = stablehlo.tuple %token, %input, %be0 : !inner
    %bp0 = stablehlo.tuple %readonly, %bi0 : !packed
    %bc0 = stablehlo.custom_call @test.native_alias.produce(%bp0) {
      api_version = 4 : i32, backend_config = {}, has_side_effect = true,
      output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [1, 1], operand_index = 0,
            operand_tuple_indices = [1, 1]>]
    } : (!packed) -> !packed
    %br0 = stablehlo.get_tuple_element %bc0[1] : (!packed) -> !inner
    %bqt = stablehlo.get_tuple_element %br0[0] : (!inner) -> !stablehlo.token
    %bqv = stablehlo.get_tuple_element %br0[1] : (!inner) -> tensor<1x4xi32>
    %be1 = stablehlo.tuple : tuple<>
    %bi1 = stablehlo.tuple %bqt, %bqv, %be1 : !inner
    %bp1 = stablehlo.tuple %readonly, %bi1 : !packed
    %bc1 = stablehlo.custom_call @test.native_alias.mutate(%bp1) {
      api_version = 4 : i32, backend_config = {}, has_side_effect = true,
      output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [1, 1], operand_index = 0,
            operand_tuple_indices = [1, 1]>]
    } : (!packed) -> !packed
    %br1 = stablehlo.get_tuple_element %bc1[1] : (!packed) -> !inner
    %bt = stablehlo.get_tuple_element %br1[0] : (!inner) -> !stablehlo.token
    %bv = stablehlo.get_tuple_element %br1[1] : (!inner) -> tensor<1x4xi32>
    %btag = stablehlo.constant dense<2> : tensor<i32>
    stablehlo.custom_call @test.native_alias.mark(%btag) {
      api_version = 4 : i32, backend_config = {}, has_side_effect = true
    } : (tensor<i32>) -> ()
    stablehlo.return %bt, %bv : !stablehlo.token, tensor<1x4xi32>
  }) : (tensor<i1>) -> (!stablehlo.token, tensor<1x4xi32>)
  return %input, %readonly, %result : tensor<1x4xi32>, tensor<2x3xi32>, tensor<1x4xi32>
}

func.func public @run_case(%input: tensor<1x4xi32>, %readonly: tensor<2x3xi32>, %selector: tensor<i32>)
    -> (tensor<1x4xi32>, tensor<2x3xi32>, tensor<1x4xi32>) {
  %token = stablehlo.create_token : !stablehlo.token
  %out_token, %result = "stablehlo.case"(%selector) ({
    %ce0 = stablehlo.tuple : tuple<>
    %ci0 = stablehlo.tuple %token, %input, %ce0 : !inner
    %cp0 = stablehlo.tuple %readonly, %ci0 : !packed
    %cc0 = stablehlo.custom_call @test.native_alias.produce(%cp0) {
      api_version = 4 : i32, backend_config = {}, has_side_effect = true,
      output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [1, 1], operand_index = 0,
            operand_tuple_indices = [1, 1]>]
    } : (!packed) -> !packed
    %cr0 = stablehlo.get_tuple_element %cc0[1] : (!packed) -> !inner
    %cqt = stablehlo.get_tuple_element %cr0[0] : (!inner) -> !stablehlo.token
    %cqv = stablehlo.get_tuple_element %cr0[1] : (!inner) -> tensor<1x4xi32>
    %ce1 = stablehlo.tuple : tuple<>
    %ci1 = stablehlo.tuple %cqt, %cqv, %ce1 : !inner
    %cp1 = stablehlo.tuple %readonly, %ci1 : !packed
    %cc1 = stablehlo.custom_call @test.native_alias.mutate(%cp1) {
      api_version = 4 : i32, backend_config = {}, has_side_effect = true,
      output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [1, 1], operand_index = 0,
            operand_tuple_indices = [1, 1]>]
    } : (!packed) -> !packed
    %cr1 = stablehlo.get_tuple_element %cc1[1] : (!packed) -> !inner
    %ct = stablehlo.get_tuple_element %cr1[0] : (!inner) -> !stablehlo.token
    %cv = stablehlo.get_tuple_element %cr1[1] : (!inner) -> tensor<1x4xi32>
    %ctag = stablehlo.constant dense<1> : tensor<i32>
    stablehlo.custom_call @test.native_alias.mark(%ctag) {
      api_version = 4 : i32, backend_config = {}, has_side_effect = true
    } : (tensor<i32>) -> ()
    stablehlo.return %ct, %cv : !stablehlo.token, tensor<1x4xi32>
  }, {
    %de0 = stablehlo.tuple : tuple<>
    %di0 = stablehlo.tuple %token, %input, %de0 : !inner
    %dp0 = stablehlo.tuple %readonly, %di0 : !packed
    %dc0 = stablehlo.custom_call @test.native_alias.produce(%dp0) {
      api_version = 4 : i32, backend_config = {}, has_side_effect = true,
      output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [1, 1], operand_index = 0,
            operand_tuple_indices = [1, 1]>]
    } : (!packed) -> !packed
    %dr0 = stablehlo.get_tuple_element %dc0[1] : (!packed) -> !inner
    %dqt = stablehlo.get_tuple_element %dr0[0] : (!inner) -> !stablehlo.token
    %dqv = stablehlo.get_tuple_element %dr0[1] : (!inner) -> tensor<1x4xi32>
    %de1 = stablehlo.tuple : tuple<>
    %di1 = stablehlo.tuple %dqt, %dqv, %de1 : !inner
    %dp1 = stablehlo.tuple %readonly, %di1 : !packed
    %dc1 = stablehlo.custom_call @test.native_alias.mutate(%dp1) {
      api_version = 4 : i32, backend_config = {}, has_side_effect = true,
      output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [1, 1], operand_index = 0,
            operand_tuple_indices = [1, 1]>]
    } : (!packed) -> !packed
    %dr1 = stablehlo.get_tuple_element %dc1[1] : (!packed) -> !inner
    %dt = stablehlo.get_tuple_element %dr1[0] : (!inner) -> !stablehlo.token
    %dv = stablehlo.get_tuple_element %dr1[1] : (!inner) -> tensor<1x4xi32>
    %dtag = stablehlo.constant dense<2> : tensor<i32>
    stablehlo.custom_call @test.native_alias.mark(%dtag) {
      api_version = 4 : i32, backend_config = {}, has_side_effect = true
    } : (tensor<i32>) -> ()
    stablehlo.return %dt, %dv : !stablehlo.token, tensor<1x4xi32>
  }, {
    %ee0 = stablehlo.tuple : tuple<>
    %ei0 = stablehlo.tuple %token, %input, %ee0 : !inner
    %ep0 = stablehlo.tuple %readonly, %ei0 : !packed
    %ec0 = stablehlo.custom_call @test.native_alias.produce(%ep0) {
      api_version = 4 : i32, backend_config = {}, has_side_effect = true,
      output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [1, 1], operand_index = 0,
            operand_tuple_indices = [1, 1]>]
    } : (!packed) -> !packed
    %er0 = stablehlo.get_tuple_element %ec0[1] : (!packed) -> !inner
    %eqt = stablehlo.get_tuple_element %er0[0] : (!inner) -> !stablehlo.token
    %eqv = stablehlo.get_tuple_element %er0[1] : (!inner) -> tensor<1x4xi32>
    %ee1 = stablehlo.tuple : tuple<>
    %ei1 = stablehlo.tuple %eqt, %eqv, %ee1 : !inner
    %ep1 = stablehlo.tuple %readonly, %ei1 : !packed
    %ec1 = stablehlo.custom_call @test.native_alias.mutate(%ep1) {
      api_version = 4 : i32, backend_config = {}, has_side_effect = true,
      output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [1, 1], operand_index = 0,
            operand_tuple_indices = [1, 1]>]
    } : (!packed) -> !packed
    %er1 = stablehlo.get_tuple_element %ec1[1] : (!packed) -> !inner
    %et = stablehlo.get_tuple_element %er1[0] : (!inner) -> !stablehlo.token
    %ev = stablehlo.get_tuple_element %er1[1] : (!inner) -> tensor<1x4xi32>
    %etag = stablehlo.constant dense<3> : tensor<i32>
    stablehlo.custom_call @test.native_alias.mark(%etag) {
      api_version = 4 : i32, backend_config = {}, has_side_effect = true
    } : (tensor<i32>) -> ()
    stablehlo.return %et, %ev : !stablehlo.token, tensor<1x4xi32>
  }) : (tensor<i32>) -> (!stablehlo.token, tensor<1x4xi32>)
  return %input, %readonly, %result : tensor<1x4xi32>, tensor<2x3xi32>, tensor<1x4xi32>
}

func.func public @run_while(%input: tensor<1x4xi32>, %readonly: tensor<2x3xi32>, %selector: tensor<i32>)
    -> (tensor<1x4xi32>, tensor<2x3xi32>, tensor<1x4xi32>) {
  %zero = stablehlo.constant dense<0> : tensor<i32>
  %one = stablehlo.constant dense<1> : tensor<i32>
  %token = stablehlo.create_token : !stablehlo.token
  %count, %result, %out_token = stablehlo.while(%i = %zero, %w = %input, %tk = %token)
      : tensor<i32>, tensor<1x4xi32>, !stablehlo.token cond {
    %condition = stablehlo.compare LT, %i, %selector : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %condition : tensor<i1>
  } do {
    %fe0 = stablehlo.tuple : tuple<>
    %fi0 = stablehlo.tuple %tk, %w, %fe0 : !inner
    %fp0 = stablehlo.tuple %readonly, %fi0 : !packed
    %fc0 = stablehlo.custom_call @test.native_alias.produce(%fp0) {
      api_version = 4 : i32, backend_config = {}, has_side_effect = true,
      output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [1, 1], operand_index = 0,
            operand_tuple_indices = [1, 1]>]
    } : (!packed) -> !packed
    %fr0 = stablehlo.get_tuple_element %fc0[1] : (!packed) -> !inner
    %fqt = stablehlo.get_tuple_element %fr0[0] : (!inner) -> !stablehlo.token
    %fqv = stablehlo.get_tuple_element %fr0[1] : (!inner) -> tensor<1x4xi32>
    %fe1 = stablehlo.tuple : tuple<>
    %fi1 = stablehlo.tuple %fqt, %fqv, %fe1 : !inner
    %fp1 = stablehlo.tuple %readonly, %fi1 : !packed
    %fc1 = stablehlo.custom_call @test.native_alias.mutate(%fp1) {
      api_version = 4 : i32, backend_config = {}, has_side_effect = true,
      output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [1, 1], operand_index = 0,
            operand_tuple_indices = [1, 1]>]
    } : (!packed) -> !packed
    %fr1 = stablehlo.get_tuple_element %fc1[1] : (!packed) -> !inner
    %ft = stablehlo.get_tuple_element %fr1[0] : (!inner) -> !stablehlo.token
    %fv = stablehlo.get_tuple_element %fr1[1] : (!inner) -> tensor<1x4xi32>
    %ftag = stablehlo.constant dense<4> : tensor<i32>
    stablehlo.custom_call @test.native_alias.mark(%ftag) {
      api_version = 4 : i32, backend_config = {}, has_side_effect = true
    } : (tensor<i32>) -> ()
    %next = stablehlo.add %i, %one : tensor<i32>
    stablehlo.return %next, %fv, %ft : tensor<i32>, tensor<1x4xi32>, !stablehlo.token
  }
  return %input, %readonly, %result : tensor<1x4xi32>, tensor<2x3xi32>, tensor<1x4xi32>
}
