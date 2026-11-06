// A synchronous effect after an outfeed, as the synchronous token closure
// leaves it for a registered custom call: the effect's import waits on the
// outfeed through its iree.abi.wait argument.
module {
  func.func private @effects.mark_after(!stablehlo.token {iree.abi.wait})
      attributes {iree.abi.model = "coarse-fences", iree.abi.await_completion}

  func.func public @outfeed_then_mark()
      attributes {iree.abi.model = "coarse-fences"} {
    %token = stablehlo.create_token : !stablehlo.token
    %sent = "stablehlo.outfeed"(%token) {outfeed_config = "before"}
        : (!stablehlo.token) -> !stablehlo.token
    func.call @effects.mark_after(%sent) : (!stablehlo.token) -> ()
    return
  }
}
