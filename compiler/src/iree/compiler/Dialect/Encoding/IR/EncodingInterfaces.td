// Copyright 2024 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_DIALECT_ENCODING_INTERFACES
#define IREE_DIALECT_ENCODING_INTERFACES

include "iree/compiler/Dialect/Encoding/IR/EncodingBase.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"

//===----------------------------------------------------------------------===//
// Attribute Interfaces
//===----------------------------------------------------------------------===//

def IREEEncoding_LayoutResolverAttr :
  AttrInterface<"LayoutResolverAttr"> {
  let cppNamespace = "::mlir::iree_compiler::IREE::Encoding";
  let description = [{
    Interface used to query layout information needed to serialize encoding
    attributes.

    Any backend can implement encoding resolvers that implement the interface
    to interpret an encoding layout based on their needs.
  }];

  let methods = [
    InterfaceMethod<
      /*desc=*/[{
        Returns a new encoding resolver with simplified configuration/layouts.
        Attribute is immutable in MLIR concept. Different attributes can
        implement attribute interface methods differently, and they can carry
        target configuration (e.g., cpu features) for further lowering. However,
        some configuration/parameters can be dropped as long as they are no
        longer needed in the progressively lowering. This method provides a
        mechanism for encoding resolver to carry needed information for encoding
        specialization. It is intended to see an encoding resolver without any
        parameter because it makes IR dump less verbose.
      }],
      /*retTy=*/"::mlir::Attribute",
      /*methodName=*/"cloneWithSimplifiedConfig",
      /*args=*/(ins
        "::mlir::DictionaryAttr":$config
      ),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        assert(false && "unimplemented interface method");
        return {};
      }]
    >,
    InterfaceMethod<
      /*desc=*/[{
        Returns the attribute implementing the which is either common format or
        wrapped by an attribute that implements the `SerializableAttr`
        interface. Returns nullptr if it fails to get the layout.
        If it is in common format (e.g., a regular tensor type), we can easily
        calculate the storage size. Otherwise, we will need a hook from
        external, and the hook can come from an attribute that implements the
        `SerializableAttr` interface.
      }],
      /*retTy=*/"::mlir::Attribute",
      /*methodName=*/"getLayout",
      /*args=*/(ins
        "::mlir::RankedTensorType":$type
      ),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        assert(false && "unimplemented interface method");
        return {};
      }]
    >,
    InterfaceMethod<
      /*desc=*/[{
        Returns a unified encoding attribute given a list of candidate encoding
        attributes. This is used when multiple encodings are used for the same
        source data and need to be unified to a single encoding.

        Returns nullptr if it fails to get a unified encoding. Callers then
        keep each use's own encoding instead of unifying them.

        The resolver implementation can create any encoding based on
        backend-specific heuristics. The returned encoding does not need to be
        one of the input encodings - for example, a resolver might return an
        identity encoding for simplicity, or synthesize a new encoding that
        introduces less overheads in relayout.
      }],
      /*retTy=*/"::mlir::Attribute",
      /*methodName=*/"getUnifiedEncoding",
      /*args=*/(ins
        "llvm::ArrayRef<::mlir::Attribute>":$encodings
      ),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        // TODO(hanchung): Remove the assertion once we know what to do for the
        // default implementation.
        assert(false && "unimplemented interface method");
        return {};
      }]
    >
  ];
}

def IREEEncoding_SerializableAttr :
  AttrInterface<"SerializableAttr"> {
  let cppNamespace = "::mlir::iree_compiler::IREE::Encoding";
  let description = [{
    An interface that describes encoding properties and should have enough
    information for later transformation if the encoding is serialized.

    An encoding has two states, verbose encoding and serialized encoding. An
    encoding can be set with high level encoded information, e.g., operation
    type, element types of operands, etc.

    During the lowering, the virtual encodings are progressively lowered to
    physical operations and types. At some point, an encoding could be in a
    middle state, where the final serialized data is encoded in the attribute.
    I.e., the high level information is replaced with serialized information,
    and they are no longer needed. The interface methods are intended to help
    the lowering.

    There are few core methods:

    - `isSerialized`: checks if the encoding is serialized or not.
    - `cloneWithLayouts`: creates a serializable encoding with the layouts
      information.
    - The rest of methods that interpret the encodings. E.g.,
      `calculateStorageSizeInBytes` is the method to parse layouts and produce
      the storage size in bytes.

    The attributes implementing this interface may be target-specific or general
    enough to be shared across backends, depending on the layouts used.
  }];

  let methods = [
    InterfaceMethod<
      /*desc=*/[{
        Returns true iff the attribute already has the serialized information.
      }],
      /*retTy=*/"bool",
      /*methodName=*/"isSerialized",
      /*args=*/(ins
      ),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return false;
      }]
    >,
    InterfaceMethod<
      /*desc=*/[{
        Returns true if the encoding can be dropped after storage element-type
        legalization has consumed its information, without any further
        encoding-specific tensor materialization. This does not permit dropping
        the encoding before element-type legalization.
      }],
      /*retTy=*/"bool",
      /*methodName=*/"canDropWithoutTensorMaterialization",
      /*args=*/(ins),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return false;
      }]
    >,
    InterfaceMethod<
      /*desc=*/[{
        Returns true if importing this encoding may bypass buffer-view metadata
        assertions. This bypasses shape, element-type, and encoding assertions;
        it does not imply that arbitrary buffer-view metadata is valid.
      }],
      /*retTy=*/"bool",
      /*methodName=*/"canSkipBufferViewAssertions",
      /*args=*/(ins),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return false;
      }]
    >,
    InterfaceMethod<
      /*desc=*/[{
        Returns true if any otherwise-valid dimension collapse preserves the
        storage interpretation with this exact encoding attribute, including
        for dynamic dimensions. Encodings requiring a shape-specific attribute
        rewrite must not opt in; they can instead implement getCollapsedEncoding
        for callers that know the original and target shapes.
      }],
      /*retTy=*/"bool",
      /*methodName=*/"isInvariantUnderDimCollapse",
      /*args=*/(ins),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return false;
      }]
    >,
    InterfaceMethod<
      /*desc=*/[{
        Returns true if the encoding is known as an identity layout.
      }],
      /*retTy=*/"bool",
      /*methodName=*/"isIdentityLayout",
      /*args=*/(ins
      ),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return false;
      }]
    >,
    InterfaceMethod<
      /*desc=*/[{
        Creates an encoding with a new layout list. It is valid to drop any
        other optional parameters used in layout resolving, because they are
        already resolved and being attached to the encoding attribute.
      }],
      /*retTy=*/"::mlir::Attribute",
      /*methodName=*/"cloneWithLayouts",
      /*args=*/(ins
        "ArrayRef<::mlir::Attribute>":$layoutAttr
      ),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        assert(false && "unimplemented interface method");
        return {};
      }]
    >,
    InterfaceMethod<
      /*desc=*/[{
        Returns true if the encoding is compatible with `other`. By default,
        they are always compatible if any attribute is not serialized. If they
        are both serialized, the method checks if they are identical or not.
        We could do a less fuzzier match by overriding the implementation.
      }],
      /*retTy=*/"bool",
      /*methodName=*/"isCompatibleWith",
      /*args=*/(ins
        "IREE::Encoding::SerializableAttr":$other
      ),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        auto attr =
          dyn_cast_if_present<SerializableAttr>($_attr);
        if (!attr || !other) {
          return false;
        }
        if (attr.isSerialized() && other.isSerialized()) {
          return $_attr == other;
        }
        return true;
      }]
    >,
    InterfaceMethod<
      /*desc=*/[{
        Returns the storage size (in bytes) for the tensor types with an
        optional encoding. Returns Value() if the size is unknown, i.e., it can
        not be inferred with existing information.
        Returns nullptr on failure.
      }],
      /*retTy=*/"::mlir::Value",
      /*methodName=*/"calculateStorageSizeInBytes",
      /*args=*/(ins
        "::mlir::Location":$loc,
        "::mlir::OpBuilder &":$builder,
        "RankedTensorType":$type,
        "ValueRange":$dynamicDims
      ),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        assert(false && "unimplemented interface method");
        return {};
      }]
    >,
    InterfaceMethod<
      /*desc=*/[{
        Returns the storage element type, or null to use default storage
        legalization. Sub-byte types denote tightly packed elements. Integer
        types wider than `elementType` denote zero-extended bit-pattern
        containers; loads truncate them to the logical width. Floating-point
        elements are bitcast to and from their integer bit patterns, without
        numerical conversion. This is a pure query.
      }],
      /*retTy=*/"::mlir::Type",
      /*methodName=*/"getStorageElementType",
      /*args=*/(ins "::mlir::Type":$elementType),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{ return {}; }]
    >,
    InterfaceMethod<
      /*desc=*/[{
        Returns a single-result map from logical indices to the byte containing
        the element. Returns null for unsupported, unresolved or ambiguous
        layouts. This query emits no IR.

        Map dimensions are logical indices; symbols are dynamic tensor extents,
        both in tensor dimension order. Static extents are constants. Indices
        must be in bounds; lengths and one-past-the-end positions are unsupported.

        Intermediate values must be non-negative, divisors must be positive
        constants, and the result must fit in the target index type.

        Sub-byte elements may share a byte. The map does not establish whether
        a scalar access or contiguous slice copy is legal.
      }],
      /*retTy=*/"::mlir::AffineMap",
      /*methodName=*/"getStorageElementOffsetMap",
      /*args=*/(ins "::mlir::RankedTensorType":$type),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{ return {}; }]
    >,
    InterfaceMethod<
      /*desc=*/[{
        Returns the new encoding after collapsing the type from `origShape`
        to `targetShape`. If the type with this encoding cannot be collapsed,
        returns `nullptr`.
      }],
      /*retTy=*/"::mlir::Attribute",
      /*methodName=*/"getCollapsedEncoding",
      /*args=*/(ins
        "::llvm::ArrayRef<int64_t>":$origShape,
        "::llvm::ArrayRef<int64_t>":$targetShape
      ),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return nullptr;
      }]
    >,
    InterfaceMethod<
      /*desc=*/[{
        Converts the encoding for a bitcast operation. Given the shape and
        element types, returns the new shape and encoding to maintain the same
        total bit count.
        Returns failure if the conversion is not possible (e.g., bits don't
        divide evenly).
      }],
      /*retTy=*/"::llvm::FailureOr<::mlir::iree_compiler::IREE::Encoding::BitcastEncodingInfo>",
      /*methodName=*/"convertForBitcast",
      /*args=*/(ins
        "::llvm::ArrayRef<int64_t>":$shape,
        "::mlir::Type":$original_element_type,
        "::mlir::Type":$new_element_type
      ),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        assert(false && "unimplemented interface method");
        return failure();
      }]
    >,
    InterfaceMethod<
      /*desc=*/[{
        Returns the number of dynamic encoding dimensions expected for this
        encoding. This is used to validate `encoding_dims` operands on
        `set_encoding` and `unset_encoding` ops.
        Only dynamic dimensions need to be carried as operands.
        For example, a matmul encoding with iteration_sizes = [?, 128, 64]
        has 1 dynamic encoding dim (the M dimension).
        Returns std::nullopt if the number cannot be determined.
      }],
      /*retTy=*/"std::optional<int64_t>",
      /*methodName=*/"getNumDynamicEncodingDims",
      /*args=*/(ins),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return std::nullopt;
      }]
    >
  ];

  let extraClassDeclaration = [{
    /// Emits the byte offset of an element using getStorageElementOffsetMap.
    /// Returns null without emitting IR if the mapping is unavailable.
    Value calculateStorageElementOffsetInBytes(
        Location loc, OpBuilder &builder, RankedTensorType type,
        ValueRange dynamicDims, ValueRange indices);

    /// Returns true if they are the same attribute. Otherwise, returns true if
    /// both attributes implement SerializableAttr interface
    /// and they are compatible with each other.
    static bool areCompatible(Attribute lhs, Attribute rhs);

    /// Derives encoding properties for all operands and results of an operation.
    /// The operation is the source of truth for determining the encodings
    /// (e.g., a linalg.matmul determines encodings for its LHS, RHS, and result).
    ///
    /// Returns OpEncodingProperties containing encoding properties for operands
    /// and results. Each EncodingProperties bundles the encoding attribute with
    /// any dynamic values needed (e.g., M, N, K dimensions).
    ///
    /// Returns failure if the operation is not supported for encoding derivation.
    static FailureOr<IREE::Encoding::OpEncodingProperties>
    getEncodingProperties(Operation *op);
  }];
}

def IREEEncoding_LayoutMaterializerAttr :
  AttrInterface<"LayoutMaterializerAttr"> {
  let cppNamespace = "::mlir::iree_compiler::IREE::Encoding";
  let description = [{
    An interface that collects a set of methods for encoding materialization.

    These are the core methods:
    - `convertType`: converts a type to its materialized form.
    - `getOffsetsSizesStrides`: to retrieve the materialized new
      offsets, sizes and strides for load/store type operations.
    - `lowerOp`: converts an operation to its materialized form.
  }];

  let methods = [
    InterfaceMethod<
      /*desc=*/[{
        Returns the materialized form for the provided type.
      }],
      /*retTy=*/"::mlir::Type",
      /*methodName=*/"convertType",
      /*args=*/(ins
        "::mlir::Type":$type
      ),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        assert(false && "unimplemented interface method");
        return type;
      }]
    >,
    InterfaceMethod<
      /*desc=*/[{
        Returns success if materialized `newOffsets`, `newSizes` and
        `newStrides` can be calculated and set for the slice specified by
        `offsets`, `sizes` and `strides` on the dispatch tensor `type` with
        potential `dynamicDims` sizes.
      }],
      /*retTy=*/"::mlir::LogicalResult",
      /*methodName=*/"getOffsetsSizesStrides",
      /*args=*/(ins
        "::mlir::OpBuilder &":$builder,
        "::mlir::Location":$loc,
        "IREE::TensorExt::DispatchTensorType":$type,
        "::mlir::ValueRange":$dynamicDims,
        "ArrayRef<OpFoldResult>":$offsets,
        "ArrayRef<OpFoldResult>":$sizes,
        "ArrayRef<OpFoldResult>":$strides,
        "::llvm::SmallVectorImpl<OpFoldResult> &":$newOffsets,
        "::llvm::SmallVectorImpl<OpFoldResult> &":$newSizes,
        "::llvm::SmallVectorImpl<OpFoldResult> &":$newStrides
      ),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        assert(false && "unimplemented interface method");
        return failure();
      }]
    >,
    InterfaceMethod<
      /*desc=*/[{
        Returns the materialized form for the provided operation.
      }],
      /*retTy=*/"::mlir::Operation *",
      /*methodName=*/"lowerOp",
      /*args=*/(ins "::mlir::OpBuilder &":$b,
                    "::mlir::Operation *":$op,
                    "::mlir::TypeRange":$convertedResTypes,
                    "::mlir::ValueRange":$convertedOperands),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        assert(false && "unimplemented interface method");
        return nullptr;
      }]
    >
  ];
}

def IREEEncoding_ContractionEncodingAttrInterface :
  AttrInterface<"ContractionEncodingAttrInterface"> {
  let cppNamespace = "::mlir::iree_compiler::IREE::Encoding";
  let description = [{
    Interface used to query contraction information.
  }];

  let methods = [
    InterfaceMethod<
      /*desc=*/[{
        Returns the reduction dimensions. Returns std::nullopt on failure.
      }],
      /*retTy=*/"std::optional<llvm::SmallVector<int32_t>>",
      /*methodName=*/"getReductionDims",
      /*args=*/(ins
      ),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return std::nullopt;
      }]
    >
  ];
}

//===----------------------------------------------------------------------===//
// Type Interfaces
//===----------------------------------------------------------------------===//

def IREEEncoding_EncodingTypeInterface :
  TypeInterface<"EncodingTypeInterface"> {
  let cppNamespace = "::mlir::iree_compiler::IREE::Encoding";

  let description = [{
    Interface used to access/update tensor types with encodings.
  }];

  let methods = [
    InterfaceMethod<
      [{
        Returns the tensor type with the encoding.
      }],
      /*retTy=*/"::mlir::Type",
      /*methodName=*/"getEncodingType",
      /*args=*/(ins)
    >,
    InterfaceMethod<
      [{
        Returns the same type but with the updated encoding.
      }],
      /*retTy=*/"::mlir::Type",
      /*methodName=*/"updateEncoding",
      /*args=*/(ins
        "::mlir::Attribute":$encoding)
    >,
  ];
}

//===----------------------------------------------------------------------===//
// Encoding Propagation Attribute & Op Interfaces
//===----------------------------------------------------------------------===//

def IREEEncoding_PropagationAttrInterface :
  AttrInterface<"EncodingPropagationAttrInterface"> {
  let cppNamespace = "::mlir::iree_compiler::IREE::Encoding";
  let description = [{
    Interface used to query new encoding attributes resulting from propagation
    to the operands and results of operations.
  }];

  let methods = [
    InterfaceMethod<
        [{
          Returns true if the encoding can be propagated down through the
          target's owner operation.
        }],
        /*retTy=*/"bool",
        /*methodName=*/"isPropagableDown",
        /*args=*/(ins
          "::mlir::OpOperand *":$target
        ),
        /*methodBody=*/"",
        /*defaultImplementation=*/[{
            return false;
        }]
    >,
    InterfaceMethod<
        [{
          Returns true if the encoding can be propagated up through the
          target's owner operation.
        }],
        /*retTy=*/"bool",
        /*methodName=*/"isPropagableUp",
        /*args=*/(ins
          "::mlir::OpResult":$target
        ),
        /*methodBody=*/"",
        /*defaultImplementation=*/[{
            return false;
        }]
    >,
    InterfaceMethod<
        [{
          Returns the new encodings for operand and result types for the
          target's owner operation after propagating the encoding down through
          the operation.
        }],
        /*retTy=*/
        "llvm::FailureOr<::mlir::iree_compiler::IREE::Encoding::PropagationEncoding>",
        /*methodName=*/"generateSinkingEncodings",
        /*args=*/(ins
          "::mlir::OpOperand *":$target
        ),
        /*methodBody=*/"",
        /*defaultImplementation=*/[{
          return failure();
      }]
    >,
    InterfaceMethod<
        [{
          Returns the new encodings for operand and result types for the
          target's owner operation after propagating the encoding up through the
          operation.
        }],
        /*retTy=*/
        "llvm::FailureOr<::mlir::iree_compiler::IREE::Encoding::PropagationEncoding>",
        /*methodName=*/"generateBubblingEncodings",
        /*args=*/(ins
          "::mlir::OpResult":$target
        ),
        /*methodBody=*/"",
        /*defaultImplementation=*/[{
          return failure();
      }]
    >
  ];
}

def IREEEncoding_PropagationOpInterface :
  OpInterface<"EncodingPropagationOpInterface"> {
  let cppNamespace = "::mlir::iree_compiler::IREE::Encoding";
  let description = [{
      Interface used to generate new operations with new encodings.
  }];

  let methods = [
    InterfaceMethod<
        [{
          Propagate an encoding through the operation. The propagationSource
          is the result from which the encoding is being propagated, and can
          either be a result of the operation (propagating up), or a producer
          of the operation (propagating down). Returns a list of transformed
          operations for further transformation, and any new set_encoding or
          unset_encoding operations from which propagation can continue.
        }],
        /*retTy=*/
        "llvm::FailureOr<::mlir::iree_compiler::IREE::Encoding::PropagationResult>",
        /*methodName=*/"propagateEncoding",
        /*args=*/(ins
          "::mlir::RewriterBase &":$builder,
          "::mlir::iree_compiler::IREE::Encoding::PropagationEncoding":$encodings,
          "::mlir::OpOperand *":$propagationSource
        ),
        /*methodBody=*/"",
        /*defaultImplementation=*/[{
          return failure();
      }]
    >
  ];
}

#endif // IREE_DIALECT_ENCODING_INTERFACES
