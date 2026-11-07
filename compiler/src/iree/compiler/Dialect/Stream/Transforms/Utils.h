// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_DIALECT_STREAM_TRANSFORMS_UTILS_H_
#define IREE_COMPILER_DIALECT_STREAM_TRANSFORMS_UTILS_H_

#include "iree/compiler/Dialect/Stream/IR/StreamOps.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/FunctionInterfaces.h"

namespace mlir::iree_compiler::IREE::Stream {

/// Runs |callback| on each direct func.func, util.func, and util.initializer in
/// |moduleOp|, in parallel when threading is enabled. Returns failure if any
/// callback fails. The calling pass must own |moduleOp|.
/// Callbacks may read device global attributes, but may modify
/// only descendants of their supplied operation; module symbols stay stable.
LogicalResult
runOnFunctionLikeOps(ModuleOp moduleOp,
                     llvm::function_ref<LogicalResult(Operation *)> callback);

//===----------------------------------------------------------------------===//
// Dialect Interface Utilities
//===----------------------------------------------------------------------===//

/// Returns a stably sorted list of dialect interfaces of T for all dialects
/// used within the given module.
template <typename T>
SmallVector<const T *> gatherUsedDialectInterfaces(mlir::ModuleOp moduleOp) {
  SmallPtrSet<const T *, 4> resultSet;
  for (Dialect *dialect : moduleOp.getContext()->getLoadedDialects()) {
    auto *dialectInterface = dialect->getRegisteredInterface<T>();
    if (!dialectInterface) {
      continue;
    }
    resultSet.insert(dialectInterface);
  }

  // NOTE: to ensure deterministic output we sort the result so that imports are
  // always added in a consistent order.
  auto results = llvm::to_vector_of<const T *>(resultSet);
  llvm::sort(
      results, +[](const T *a, const T *b) {
        return a->getDialect()->getNamespace().compare(
                   b->getDialect()->getNamespace()) < 0;
      });
  return results;
}

//===----------------------------------------------------------------------===//
// Executable Encoding Utilities
//===----------------------------------------------------------------------===//

/// Returns the operands encodings and result encodings from the `dispatchOp` in
/// |operands| + |results| order, i.e., it returns the stripped concatenated
/// operand encodings and result encodings. If a result is tied to an operand,
/// the result encoding is skipped because it shares the same binding with the
/// tied operand.
///
/// Example 1:
///
///   %0 = stream.tensor.dispatch ...(%arg0, %c4)
///     : (tensor<4x?xf32, #encoding> in !resource, index)
///     -> tensor<4x?xf32, #encoding> in !resource
///
/// The above dispatch op does not have tied operands. Thus, it returns
///   |#resolved_encoding, whatever_without_encoding, #resolved_encoding|
///
/// Example 2:
///
///   %0 = stream.tensor.dispatch ...(%arg0, %c4) : tensor<4x?xf32, #encoding>
///     -> tensor<4x?xf32, #encoding> in %arg0
///
/// The above dispatch op ties the result to the first operand. Thus, the result
/// encoding is stripped. It returns
///   |#resolved_encoding, whatever_without_encoding|
SmallVector<Attribute> getBindingLayoutAttrs(TensorDispatchOp dispatchOp);

/// Returns true iff all the entry points are recognized:
///   - The corresponding executable is a stream.executable op.
///   - The function arguments, where the types are !stream.binding_type, are
///     only used by stream.binding.subspan ops. Furthermore, the result type of
///     subspan ops have to implement IREE::Encoding::EncodingTypeInterface.
bool recognizeDispatchEntryPoints(ModuleOp moduleOp, SymbolTable &symbolTable,
                                  TensorDispatchOp dispatchOp);

/// Updates the bindings of function arguments with encoding layouts. It only
/// updates the uses when the argument type is stream.binding_type. The bindings
/// are only used by binding subspan ops that return whatever types. Today they
/// are mostly flow tensor type. If the type implements
/// IREE::Encoding::EncodingTypeInterface type interface, the method uses the
/// interface methods to compute the type that has updated encodings (i.e.,
/// encodings with layouts) and updates the type.
LogicalResult
updateBindingEncodings(FunctionOpInterface funcOp,
                       ArrayRef<Attribute> bindingLayoutTypeAttrs);

/// Duplicates stream.executables based on the operand encodings and result
/// encodings of stream.tensor.dispatch ops. Some executables can be launched by
/// different devices. It can produce wrong codegen artifacts when bindings
/// types are encoded (i.e., the tensor type has an encoding attribute). Because
/// they can result in different layouts, especially when multi-device is
/// involved. E.g., say that device_a and device_b interpret a tensor type with
/// encodings in different layouts, and there is an executable that can be
/// launch with resources from either device_a or device_b. It is confusing what
/// the input layouts for the executable because there are two possibilities. In
/// this case, we have to duplicate the executable with updated encoding, and
/// modify the dispatch to launch proper executable based on resolved encoding
/// layouts.
LogicalResult
duplicateExecutablesPerLayoutVariant(ModuleOp moduleOp,
                                     SymbolTable &symbolTable,
                                     ArrayRef<TensorDispatchOp> candidates);

//===----------------------------------------------------------------------===//
// Slice Packing Utilities
//===----------------------------------------------------------------------===//

/// Returns the static size of a stream.resource.pack slice if |sizeValue| is
/// defined by an index constant. Slices for which this returns std::nullopt are
/// packed as dynamic slices.
std::optional<int64_t> getStaticSliceSize(Value sizeValue);

/// Returns the maximum size in bytes of a single allocation as specified by
/// |resourceConfig|. Values <= 0 (such as when max_allocation_size is omitted
/// from a #stream.resource_config) are treated as unlimited and INT64_MAX is
/// returned.
int64_t getMaxAllocationSizeOrUnlimited(
    IREE::Stream::ResourceConfigAttr resourceConfig);

/// Greedy strip packer for statically-sized slices with lifetime intervals.
/// Slices with overlapping lifetime intervals (inclusive) never overlap in
/// memory; slices with disjoint lifetimes may alias. Offsets are aligned to
/// |offsetAlignment| and slice sizes to |rangeAlignment|.
///
/// Slices are placed one at a time in the order they are added and are never
/// moved afterwards. The layout of a sequence of slices therefore does not
/// depend on slices added later, which allows predicting the total size of a
/// stream.resource.pack op before creating it by adding its static slices in
/// operand order.
///
/// This is the algorithm used by --iree-stream-layout-slices for static slices.
class StaticSlicePacker {
public:
  StaticSlicePacker(int64_t offsetAlignment, int64_t rangeAlignment)
      : offsetAlignment(offsetAlignment), rangeAlignment(rangeAlignment) {}

  /// Returns true if no slices have been added.
  bool empty() const { return reservations.empty(); }

  /// Returns the offset a slice would be placed at if it were added next.
  int64_t findOffset(int64_t lifetimeStart, int64_t lifetimeEnd,
                     int64_t size) const;

  /// Returns the total size of the packed slices if a slice were added next.
  int64_t getTotalSizeWith(int64_t lifetimeStart, int64_t lifetimeEnd,
                           int64_t size) const;

  /// Adds a slice and returns the offset it was placed at.
  int64_t add(int64_t lifetimeStart, int64_t lifetimeEnd, int64_t size);

  /// Returns the total size of all added slices aligned to |rangeAlignment|.
  int64_t getTotalSize() const;

private:
  struct Reservation {
    int64_t lifetimeStart = 0;
    int64_t lifetimeEnd = 0;
    int64_t offset = 0;
    int64_t alignedSize = 0;
  };

  int64_t offsetAlignment;
  int64_t rangeAlignment;
  // Reservations sorted by ascending offset.
  SmallVector<Reservation> reservations;
  // End of the highest reservation (not aligned).
  int64_t highwaterMark = 0;
};

} // namespace mlir::iree_compiler::IREE::Stream

#endif // IREE_COMPILER_DIALECT_STREAM_TRANSFORMS_UTILS_H_
