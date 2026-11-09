// Two ranks: an all-gather, an all-reduce sum (a HAL reduction) and an
// all-reduce subtract (a generic reducer: an all-gather and an ordered fold).
module @multirank attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
  func.func @run(%x: tensor<2x3xi32>) -> (tensor<4x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>) {
    %gathered = "stablehlo.all_gather"(%x) {all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x3xi32>) -> tensor<4x3xi32>
    %sum = "stablehlo.all_reduce"(%x) ({
    ^bb0(%a: tensor<i32>, %b: tensor<i32>):
      %s = stablehlo.add %a, %b : tensor<i32>
      stablehlo.return %s : tensor<i32>
    }) {channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x3xi32>) -> tensor<2x3xi32>
    %diff = "stablehlo.all_reduce"(%x) ({
    ^bb0(%a: tensor<i32>, %b: tensor<i32>):
      %d = stablehlo.subtract %a, %b : tensor<i32>
      stablehlo.return %d : tensor<i32>
    }) {channel_handle = #stablehlo.channel_handle<handle = 3, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x3xi32>) -> tensor<2x3xi32>
    return %gathered, %sum, %diff : tensor<4x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>
  }
  // Async entry points: they return before their work completes and signal
  // the caller's fence. scale_async has no collectives.
  func.func @run_async(%x: tensor<2x3xi32>) -> tensor<2x3xi32> attributes {iree.abi.model = "coarse-fences"} {
    %sum = "stablehlo.all_reduce"(%x) ({
    ^bb0(%a: tensor<i32>, %b: tensor<i32>):
      %s = stablehlo.add %a, %b : tensor<i32>
      stablehlo.return %s : tensor<i32>
    }) {channel_handle = #stablehlo.channel_handle<handle = 4, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x3xi32>) -> tensor<2x3xi32>
    return %sum : tensor<2x3xi32>
  }
  func.func @scale_async(%x: tensor<2x3xi32>) -> tensor<2x3xi32> attributes {iree.abi.model = "coarse-fences"} {
    %c = stablehlo.constant dense<3> : tensor<2x3xi32>
    %y = stablehlo.multiply %x, %c : tensor<2x3xi32>
    return %y : tensor<2x3xi32>
  }
  // A dynamic generic reducer: its gather sends each rank's runtime extent.
  func.func @dynamic_gather(%x: tensor<?x3xi32>) -> tensor<?x3xi32> {
    %result = "stablehlo.all_gather"(%x) {
      all_gather_dim = 0 : i64,
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
    } : (tensor<?x3xi32>) -> tensor<?x3xi32>
    return %result : tensor<?x3xi32>
  }

  func.func @dynamic_split_concat(%x: tensor<?x3xi32>) -> tensor<?x?xi32> {
    %result = "stablehlo.all_to_all"(%x) {
      split_dimension = 0 : i64, concat_dimension = 1 : i64,
      split_count = 2 : i64,
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
    } : (tensor<?x3xi32>) -> tensor<?x?xi32>
    return %result : tensor<?x?xi32>
  }

  func.func @run_dynamic(%x: tensor<?x3xi32>) -> tensor<?x3xi32> {
    %diff = "stablehlo.all_reduce"(%x) ({
    ^bb0(%a: tensor<i32>, %b: tensor<i32>):
      %d = stablehlo.subtract %a, %b : tensor<i32>
      stablehlo.return %d : tensor<i32>
    }) {channel_handle = #stablehlo.channel_handle<handle = 5, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<?x3xi32>) -> tensor<?x3xi32>
    return %diff : tensor<?x3xi32>
  }
  // Non-native element types move through all-gather, all-to-all and
  // broadcast, and a reduce-scatter with a reducer HAL lacks runs through
  // all-reduce. A sum reducer wider than its i16 operand promotes first, and a
  // complex sum reduces its parts natively.
  func.func @run_types(%x: tensor<2x3xi32>) -> (tensor<4x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>, tensor<1x3xi32>, tensor<1x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>) {
    %zero = stablehlo.constant dense<0> : tensor<2x3xi32>
    %b = stablehlo.compare GT, %x, %zero : (tensor<2x3xi32>, tensor<2x3xi32>) -> tensor<2x3xi1>
    %bg = "stablehlo.all_gather"(%b) {all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 6, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x3xi1>) -> tensor<4x3xi1>
    %bgi = stablehlo.convert %bg : (tensor<4x3xi1>) -> tensor<4x3xi32>
    %re = stablehlo.convert %x : (tensor<2x3xi32>) -> tensor<2x3xf32>
    %two = stablehlo.constant dense<2.0> : tensor<2x3xf32>
    %im = stablehlo.multiply %re, %two : tensor<2x3xf32>
    %c = stablehlo.complex %re, %im : tensor<2x3xcomplex<f32>>
    %ca = "stablehlo.all_to_all"(%c) {split_dimension = 0 : i64, concat_dimension = 0 : i64, split_count = 2 : i64, channel_handle = #stablehlo.channel_handle<handle = 7, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x3xcomplex<f32>>) -> tensor<2x3xcomplex<f32>>
    %car = stablehlo.real %ca : (tensor<2x3xcomplex<f32>>) -> tensor<2x3xf32>
    %cai = stablehlo.imag %ca : (tensor<2x3xcomplex<f32>>) -> tensor<2x3xf32>
    %cari = stablehlo.convert %car : (tensor<2x3xf32>) -> tensor<2x3xi32>
    %caii = stablehlo.convert %cai : (tensor<2x3xf32>) -> tensor<2x3xi32>
    %q = stablehlo.convert %re : (tensor<2x3xf32>) -> tensor<2x3xf8E5M2>
    %qb = "stablehlo.collective_broadcast"(%q) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x3xf8E5M2>) -> tensor<2x3xf8E5M2>
    %qbf = stablehlo.convert %qb : (tensor<2x3xf8E5M2>) -> tensor<2x3xf32>
    %qbi = stablehlo.convert %qbf : (tensor<2x3xf32>) -> tensor<2x3xi32>
    %rs = "stablehlo.reduce_scatter"(%x) ({
    ^bb0(%a: tensor<i32>, %bb: tensor<i32>):
      %d = stablehlo.subtract %a, %bb : tensor<i32>
      stablehlo.return %d : tensor<i32>
    }) {scatter_dimension = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 9, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x3xi32>) -> tensor<1x3xi32>
    %narrow = stablehlo.convert %x : (tensor<2x3xi32>) -> tensor<2x3xi16>
    %wide = "stablehlo.reduce_scatter"(%narrow) ({
    ^bb0(%a: tensor<i32>, %bb: tensor<i32>):
      %s = stablehlo.add %a, %bb : tensor<i32>
      stablehlo.return %s : tensor<i32>
    }) {scatter_dimension = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 15, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x3xi16>) -> tensor<1x3xi32>
    %csum = "stablehlo.all_reduce"(%c) ({
    ^bb0(%a: tensor<complex<f32>>, %bb: tensor<complex<f32>>):
      %s = stablehlo.add %a, %bb : tensor<complex<f32>>
      stablehlo.return %s : tensor<complex<f32>>
    }) {channel_handle = #stablehlo.channel_handle<handle = 16, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x3xcomplex<f32>>) -> tensor<2x3xcomplex<f32>>
    %csr = stablehlo.real %csum : (tensor<2x3xcomplex<f32>>) -> tensor<2x3xf32>
    %csi = stablehlo.imag %csum : (tensor<2x3xcomplex<f32>>) -> tensor<2x3xf32>
    %csri = stablehlo.convert %csr : (tensor<2x3xf32>) -> tensor<2x3xi32>
    %csii = stablehlo.convert %csi : (tensor<2x3xf32>) -> tensor<2x3xi32>
    %xor = "stablehlo.all_reduce"(%x) ({
    ^bb0(%a: tensor<i32>, %bb: tensor<i32>):
      %s = stablehlo.xor %a, %bb : tensor<i32>
      stablehlo.return %s : tensor<i32>
    }) {channel_handle = #stablehlo.channel_handle<handle = 17, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x3xi32>) -> tensor<2x3xi32>
    %bxor = "stablehlo.all_reduce"(%b) ({
    ^bb0(%a: tensor<i1>, %bb: tensor<i1>):
      %s = stablehlo.xor %a, %bb : tensor<i1>
      stablehlo.return %s : tensor<i1>
    }) {channel_handle = #stablehlo.channel_handle<handle = 18, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x3xi1>) -> tensor<2x3xi1>
    %bxori = stablehlo.convert %bxor : (tensor<2x3xi1>) -> tensor<2x3xi32>
    %bf = stablehlo.convert %b : (tensor<2x3xi1>) -> tensor<2x3xf8E5M2>
    %fdiff = "stablehlo.all_reduce"(%bf) ({
    ^bb0(%a: tensor<f8E5M2>, %bb: tensor<f8E5M2>):
      %d = stablehlo.subtract %a, %bb : tensor<f8E5M2>
      stablehlo.return %d : tensor<f8E5M2>
    }) {channel_handle = #stablehlo.channel_handle<handle = 19, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x3xf8E5M2>) -> tensor<2x3xf8E5M2>
    %fdifff = stablehlo.convert %fdiff : (tensor<2x3xf8E5M2>) -> tensor<2x3xf32>
    %fdiffi = stablehlo.convert %fdifff : (tensor<2x3xf32>) -> tensor<2x3xi32>
    return %bgi, %cari, %caii, %qbi, %rs, %wide, %csri, %csii, %xor, %bxori, %fdiffi : tensor<4x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>, tensor<1x3xi32>, tensor<1x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>
  }
  // Rooted collectives: static roots come first in their group, dynamic roots
  // name a group position per result, and non-root ranks of a reduce get zeros.
  func.func @run_roots(%x: tensor<2x3xi32>) -> (tensor<2x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>) {
    %b = "stablehlo.collective_broadcast"(%x) {replica_groups = dense<[[1, 0]]> : tensor<1x2xi64>} : (tensor<2x3xi32>) -> tensor<2x3xi32>
    %r = "stablehlo.collective_reduce"(%x) ({
    ^bb0(%a: tensor<i32>, %bb: tensor<i32>):
      %s = stablehlo.add %a, %bb : tensor<i32>
      stablehlo.return %s : tensor<i32>
    }) {replica_groups = dense<[[1, 0]]> : tensor<1x2xi64>} : (tensor<2x3xi32>) -> tensor<2x3xi32>
    %f = stablehlo.convert %x : (tensor<2x3xi32>) -> tensor<2x3xf32>
    %roots = stablehlo.constant dense<[1, 0]> : tensor<2xi32>
    %d:2 = "stablehlo.collective_broadcast"(%x, %f, %roots) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, has_dynamic_root} : (tensor<2x3xi32>, tensor<2x3xf32>, tensor<2xi32>) -> (tensor<2x3xi32>, tensor<2x3xf32>)
    %d1 = stablehlo.convert %d#1 : (tensor<2x3xf32>) -> tensor<2x3xi32>
    %root = stablehlo.constant dense<[1]> : tensor<1xi32>
    %rd = "stablehlo.collective_reduce"(%x, %root) ({
    ^bb0(%a: tensor<i32>, %bb: tensor<i32>):
      %s = stablehlo.subtract %a, %bb : tensor<i32>
      stablehlo.return %s : tensor<i32>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, has_dynamic_root} : (tensor<2x3xi32>, tensor<1xi32>) -> tensor<2x3xi32>
    return %b, %r, %d#0, %d1, %rd : tensor<2x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>
  }

  // Quantized reductions requantize each pairwise step. Rank 0 receives nothing
  // from the permute or the broadcast, so it holds the zero point, which
  // dequantizes to 0.
  func.func @run_quantized(%x: tensor<2x3xi32>) -> (tensor<2x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>) {
    %f = stablehlo.convert %x : (tensor<2x3xi32>) -> tensor<2x3xf32>
    %q = stablehlo.uniform_quantize %f : (tensor<2x3xf32>) -> tensor<2x3x!quant.uniform<i8:f32, 1.0:17>>
    %sum = "stablehlo.all_reduce"(%q) ({
    ^bb0(%a: tensor<!quant.uniform<i8:f32, 1.0:17>>, %b: tensor<!quant.uniform<i8:f32, 1.0:17>>):
      %s = stablehlo.add %a, %b : tensor<!quant.uniform<i8:f32, 1.0:17>>
      stablehlo.return %s : tensor<!quant.uniform<i8:f32, 1.0:17>>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x3x!quant.uniform<i8:f32, 1.0:17>>) -> tensor<2x3x!quant.uniform<i8:f32, 1.0:17>>
    %sum_f = stablehlo.uniform_dequantize %sum : (tensor<2x3x!quant.uniform<i8:f32, 1.0:17>>) -> tensor<2x3xf32>
    %sum_i = stablehlo.convert %sum_f : (tensor<2x3xf32>) -> tensor<2x3xi32>
    %u = stablehlo.uniform_quantize %f : (tensor<2x3xf32>) -> tensor<2x3x!quant.uniform<u8:f32, 1.0:100>>
    %moved = "stablehlo.collective_permute"(%u) {source_target_pairs = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x3x!quant.uniform<u8:f32, 1.0:100>>) -> tensor<2x3x!quant.uniform<u8:f32, 1.0:100>>
    %b = stablehlo.uniform_quantize %f : (tensor<2x3xf32>) -> tensor<2x3x!quant.uniform<i8:f32, 1.0:-5>>
    %sent = "stablehlo.collective_broadcast"(%b) {replica_groups = dense<[[1]]> : tensor<1x1xi64>} : (tensor<2x3x!quant.uniform<i8:f32, 1.0:-5>>) -> tensor<2x3x!quant.uniform<i8:f32, 1.0:-5>>
    %moved_f = stablehlo.uniform_dequantize %moved : (tensor<2x3x!quant.uniform<u8:f32, 1.0:100>>) -> tensor<2x3xf32>
    %sent_f = stablehlo.uniform_dequantize %sent : (tensor<2x3x!quant.uniform<i8:f32, 1.0:-5>>) -> tensor<2x3xf32>
    %moved_i = stablehlo.convert %moved_f : (tensor<2x3xf32>) -> tensor<2x3xi32>
    %sent_i = stablehlo.convert %sent_f : (tensor<2x3xf32>) -> tensor<2x3xi32>
    return %sum_i, %moved_i, %sent_i : tensor<2x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>
  }
  func.func @run_global_reduce(%x: tensor<2x3xi32>) -> tensor<2x3xi32> {
    %r = "stablehlo.collective_reduce"(%x) ({
    ^bb0(%a: tensor<i32>, %b: tensor<i32>):
      %s = stablehlo.add %a, %b : tensor<i32>
      stablehlo.return %s : tensor<i32>
    }) {replica_groups = dense<[[1, 0]]> : tensor<1x2xi64>, channel_handle = #stablehlo.channel_handle<handle = 12, type = 0>, use_global_device_ids} : (tensor<2x3xi32>) -> tensor<2x3xi32>
    return %r : tensor<2x3xi32>
  }
  // Device transfers use cross-replica handles. Both ranks send, then receive
  // after a token joined from the send and a fresh one.
  func.func @exchange(%x: tensor<2x3xi32>) -> tensor<2x3xi32> {
    %t0 = stablehlo.create_token : !stablehlo.token
    %t1 = "stablehlo.send"(%x, %t0) {channel_handle = #stablehlo.channel_handle<handle = 0, type = 1>, is_host_transfer = false, source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>} : (tensor<2x3xi32>, !stablehlo.token) -> !stablehlo.token
    %t2 = stablehlo.after_all %t0, %t1 : !stablehlo.token
    %r:2 = "stablehlo.recv"(%t2) {channel_handle = #stablehlo.channel_handle<handle = 0, type = 1>, is_host_transfer = false, source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>} : (!stablehlo.token) -> (tensor<2x3xi32>, !stablehlo.token)
    return %r#0 : tensor<2x3xi32>
  }
  // An empty message from rank 0 to rank 1, then two payloads each way.
  func.func @empty_then_variadic(%x: tensor<2x3xi32>) -> (tensor<2x3xi32>, tensor<1x3xi32>) {
    %t0 = stablehlo.create_token : !stablehlo.token
    %t1 = "stablehlo.send"(%t0) {channel_handle = #stablehlo.channel_handle<handle = -1, type = 1>, is_host_transfer = false, source_target_pairs = dense<[[0, 1]]> : tensor<1x2xi64>} : (!stablehlo.token) -> !stablehlo.token
    %t2 = "stablehlo.recv"(%t1) {channel_handle = #stablehlo.channel_handle<handle = -1, type = 1>, is_host_transfer = false, source_target_pairs = dense<[[0, 1]]> : tensor<1x2xi64>} : (!stablehlo.token) -> !stablehlo.token
    %row = stablehlo.slice %x [0:1, 0:3] : (tensor<2x3xi32>) -> tensor<1x3xi32>
    %t3 = "stablehlo.send"(%x, %row, %t2) {channel_handle = #stablehlo.channel_handle<handle = -2, type = 1>, is_host_transfer = false, source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>} : (tensor<2x3xi32>, tensor<1x3xi32>, !stablehlo.token) -> !stablehlo.token
    %r:3 = "stablehlo.recv"(%t3) {channel_handle = #stablehlo.channel_handle<handle = -2, type = 1>, is_host_transfer = false, source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>} : (!stablehlo.token) -> (tensor<2x3xi32>, tensor<1x3xi32>, !stablehlo.token)
    return %r#0, %r#1 : tensor<2x3xi32>, tensor<1x3xi32>
  }
  // The caller's token orders a send and a receive; the receive's token returns.
  func.func @transfer_after(%x: tensor<2x3xi32>, %t: !stablehlo.token) -> (tensor<2x3xi32>, !stablehlo.token) {
    %t1 = "stablehlo.send"(%x, %t) {channel_handle = #stablehlo.channel_handle<handle = -3, type = 1>, is_host_transfer = false, source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>} : (tensor<2x3xi32>, !stablehlo.token) -> !stablehlo.token
    %r:2 = "stablehlo.recv"(%t1) {channel_handle = #stablehlo.channel_handle<handle = -3, type = 1>, is_host_transfer = false, source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>} : (!stablehlo.token) -> (tensor<2x3xi32>, !stablehlo.token)
    return %r#0, %r#1 : tensor<2x3xi32>, !stablehlo.token
  }
  // Rank 0 sends to rank 1, which may receive after rank 0 has returned.
  func.func @one_way(%x: tensor<2x3xi32>) -> tensor<2x3xi32> attributes {iree.abi.model = "coarse-fences"} {
    %t0 = stablehlo.create_token : !stablehlo.token
    %t1 = "stablehlo.send"(%x, %t0) {channel_handle = #stablehlo.channel_handle<handle = -4, type = 1>, is_host_transfer = false, source_target_pairs = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x3xi32>, !stablehlo.token) -> !stablehlo.token
    %r:2 = "stablehlo.recv"(%t1) {channel_handle = #stablehlo.channel_handle<handle = -4, type = 1>, is_host_transfer = false, source_target_pairs = dense<[[0, 1]]> : tensor<1x2xi64>} : (!stablehlo.token) -> (tensor<2x3xi32>, !stablehlo.token)
    return %r#0 : tensor<2x3xi32>
  }
  // Rank 1 is outside the only group: it receives zeros.
  func.func @run_outside(%x: tensor<2x3xi32>) -> tensor<2x3xi32> {
    %b = "stablehlo.collective_broadcast"(%x) {replica_groups = dense<[[0]]> : tensor<1x1xi64>} : (tensor<2x3xi32>) -> tensor<2x3xi32>
    return %b : tensor<2x3xi32>
  }
  // Reducers with assertions keep them per element: a plain one on the
  // accumulator, and one inside a taken branch.
  func.func @run_checked(%x: tensor<2x3xi32>) -> (tensor<2x3xi32>, tensor<2x3xi32>) {
    %f = stablehlo.convert %x : (tensor<2x3xi32>) -> tensor<2x3xf32>
    %checked = "stablehlo.all_reduce"(%f) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %zero = stablehlo.constant dense<0.0> : tensor<f32>
      %valid = stablehlo.compare GE, %a, %zero, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.custom_call @shape_assertion(%valid) {error_message = "negative accumulator", has_side_effect = true} : (tensor<i1>) -> ()
      %s = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %s : tensor<f32>
    }) {channel_handle = #stablehlo.channel_handle<handle = 20, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x3xf32>) -> tensor<2x3xf32>
    %nested = "stablehlo.all_reduce"(%f) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %predicate = stablehlo.compare GT, %a, %b, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %condition = tensor.extract %predicate[] : tensor<i1>
      %selected = scf.if %condition -> (tensor<f32>) {
        stablehlo.custom_call @shape_assertion(%predicate) {error_message = "nested shape check", has_side_effect = true} : (tensor<i1>) -> ()
        %one = stablehlo.constant dense<1.0> : tensor<f32>
        %s = stablehlo.add %a, %one : tensor<f32>
        scf.yield %s : tensor<f32>
      } else {
        %two = stablehlo.constant dense<2.0> : tensor<f32>
        %s = stablehlo.add %b, %two : tensor<f32>
        scf.yield %s : tensor<f32>
      }
      stablehlo.return %selected : tensor<f32>
    }) {channel_handle = #stablehlo.channel_handle<handle = 21, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x3xf32>) -> tensor<2x3xf32>
    %checked_i = stablehlo.convert %checked : (tensor<2x3xf32>) -> tensor<2x3xi32>
    %nested_i = stablehlo.convert %nested : (tensor<2x3xf32>) -> tensor<2x3xi32>
    return %checked_i, %nested_i : tensor<2x3xi32>, tensor<2x3xi32>
  }
}
