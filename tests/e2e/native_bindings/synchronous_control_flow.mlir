// Exercises synchronous native call order and error propagation through data
// control flow. StableHLO token projection is covered by compiler tests.
module {
  func.func private @effects.first()
  func.func private @effects.second()
  func.func private @effects.third()
  func.func private @effects.delayed()
  func.func private @effects.fail()

  func.func public @choose_if(%pred: i32) -> i32 {
    %zero = arith.constant 0 : i32
    %condition = arith.cmpi ne, %pred, %zero : i32
    %value = scf.if %condition -> (i32) {
      func.call @effects.first() : () -> ()
      %true_value = arith.constant 101 : i32
      scf.yield %true_value : i32
    } else {
      func.call @effects.second() : () -> ()
      %false_value = arith.constant 202 : i32
      scf.yield %false_value : i32
    }
    func.call @effects.first() : () -> ()
    return %value : i32
  }

  func.func public @choose_if_fail(%pred: i32) -> i32 {
    %zero = arith.constant 0 : i32
    %condition = arith.cmpi ne, %pred, %zero : i32
    %value = scf.if %condition -> (i32) {
      func.call @effects.fail() : () -> ()
      %true_value = arith.constant 909 : i32
      scf.yield %true_value : i32
    } else {
      func.call @effects.second() : () -> ()
      %false_value = arith.constant 808 : i32
      scf.yield %false_value : i32
    }
    func.call @effects.first() : () -> ()
    return %value : i32
  }

  func.func public @choose_case(%index: i32) -> i32 {
    %case_index = arith.index_cast %index : i32 to index
    %value = scf.index_switch %case_index -> i32
    case 0 {
      func.call @effects.first() : () -> ()
      %result = arith.constant 10 : i32
      scf.yield %result : i32
    }
    case 1 {
      func.call @effects.second() : () -> ()
      %result = arith.constant 20 : i32
      scf.yield %result : i32
    }
    default {
      func.call @effects.third() : () -> ()
      %result = arith.constant 30 : i32
      scf.yield %result : i32
    }
    func.call @effects.first() : () -> ()
    return %value : i32
  }

  func.func public @run_while(%trip_count: i32) -> i32 {
    %zero = arith.constant 0 : i32
    %while0_index, %while0_value = scf.while (%while0_i = %zero, %while0_v = %zero) : (i32, i32) -> (i32, i32) {
      func.call @effects.first() : () -> ()
      func.call @effects.delayed() : () -> ()
      %continue = arith.cmpi slt, %while0_i, %trip_count : i32
      scf.condition(%continue) %while0_i, %while0_v : i32, i32
    } do {
    ^bb0(%while0_body_i: i32, %while0_body_v: i32):
      func.call @effects.second() : () -> ()
      %one = arith.constant 1 : i32
      %ten = arith.constant 10 : i32
      %next_i = arith.addi %while0_body_i, %one : i32
      %next_v = arith.addi %while0_body_v, %ten : i32
      scf.yield %next_i, %next_v : i32, i32
    }
    func.call @effects.third() : () -> ()
    return %while0_value : i32
  }

  func.func public @run_while_condition_fail(%trip_count: i32) -> i32 {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %while1_index, %while1_value = scf.while (%while1_i = %zero, %while1_v = %zero) : (i32, i32) -> (i32, i32) {
      %while1_is_second = arith.cmpi eq, %while1_i, %one : i32
      scf.if %while1_is_second {
        func.call @effects.fail() : () -> ()
      } else {
        func.call @effects.first() : () -> ()
      }
      func.call @effects.delayed() : () -> ()
      %continue = arith.cmpi slt, %while1_i, %trip_count : i32
      scf.condition(%continue) %while1_i, %while1_v : i32, i32
    } do {
    ^bb0(%while1_body_i: i32, %while1_body_v: i32):
      func.call @effects.second() : () -> ()
      %step = arith.constant 1 : i32
      %next_i = arith.addi %while1_body_i, %step : i32
      %next_v = arith.addi %while1_body_v, %step : i32
      scf.yield %next_i, %next_v : i32, i32
    }
    func.call @effects.third() : () -> ()
    return %while1_value : i32
  }

  func.func public @run_while_body_fail(%trip_count: i32) -> i32 {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %while2_index, %while2_value = scf.while (%while2_i = %zero, %while2_v = %zero) : (i32, i32) -> (i32, i32) {
      func.call @effects.first() : () -> ()
      func.call @effects.delayed() : () -> ()
      %continue = arith.cmpi slt, %while2_i, %trip_count : i32
      scf.condition(%continue) %while2_i, %while2_v : i32, i32
    } do {
    ^bb0(%while2_body_i: i32, %while2_body_v: i32):
      %while2_is_second = arith.cmpi eq, %while2_body_i, %one : i32
      scf.if %while2_is_second {
        func.call @effects.fail() : () -> ()
      } else {
        func.call @effects.second() : () -> ()
      }
      %step = arith.constant 1 : i32
      %next_i = arith.addi %while2_body_i, %step : i32
      %next_v = arith.addi %while2_body_v, %step : i32
      scf.yield %next_i, %next_v : i32, i32
    }
    func.call @effects.third() : () -> ()
    return %while2_value : i32
  }
}
