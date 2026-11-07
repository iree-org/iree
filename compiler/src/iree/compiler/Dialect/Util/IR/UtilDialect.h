// Copyright 2022 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_DIALECT_UTIL_IR_UTILDIALECT_H_
#define IREE_COMPILER_DIALECT_UTIL_IR_UTILDIALECT_H_

#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"

namespace mlir::iree_compiler::IREE::Util {

/// Module-scoped obligation to preserve F32 contraction inputs. Input
/// lowerings set this unit attribute when explicit arithmetic requires it;
/// passes and nested compilations must retain it until demotion is impossible.
inline constexpr StringLiteral kPreserveF32ContractionInputsAttrName =
    "util.preserve_f32_contraction_inputs";

class UtilDialect : public Dialect {
public:
  explicit UtilDialect(MLIRContext *context);
  static StringRef getDialectNamespace() { return "util"; }

  Attribute parseAttribute(DialectAsmParser &parser, Type type) const override;
  void printAttribute(Attribute attr, DialectAsmPrinter &p) const override;

  Type parseType(DialectAsmParser &parser) const override;
  void printType(Type type, DialectAsmPrinter &os) const override;

  Operation *materializeConstant(OpBuilder &builder, Attribute value, Type type,
                                 Location loc) override;

  void getCanonicalizationPatterns(RewritePatternSet &results) const override;

  LogicalResult verifyOperationAttribute(Operation *op,
                                         NamedAttribute attr) override;

private:
  void registerAttributes();
  void registerTypes();
};

} // namespace mlir::iree_compiler::IREE::Util

#endif // IREE_COMPILER_DIALECT_UTIL_IR_UTILDIALECT_H_
