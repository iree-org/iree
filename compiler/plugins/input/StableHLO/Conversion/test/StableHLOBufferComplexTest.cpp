// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/StableHLOBufferComplex.h"
#include "compiler/plugins/input/StableHLO/Conversion/Passes.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOBufferTargets.h"
#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Utils/ComplexScalarProjection.h"

#include <gtest/gtest.h>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {
namespace {

class StableHLOBufferComplexTest : public ::testing::Test {
protected:
  StableHLOBufferComplexTest() {
    context.loadDialect<arith::ArithDialect, complex::ComplexDialect,
                        cf::ControlFlowDialect, func::FuncDialect,
                        math::MathDialect, memref::MemRefDialect,
                        mlir::stablehlo::StablehloDialect, scf::SCFDialect,
                        tensor::TensorDialect>();
  }

  void checkDecomposition(ModuleOp module) {
    ASSERT_TRUE(succeeded(verifyComplexScalarSignatures(module)));
    ASSERT_TRUE(succeeded(decomposeStableHLOBufferComplexTypes(module)));
    ASSERT_TRUE(succeeded(verify(module)));
    module.walk([&](Operation *op) {
      EXPECT_NE(op->getName().getDialectNamespace(), "complex");
      for (Type type : op->getOperandTypes()) {
        EXPECT_FALSE(isa<ComplexType>(type));
      }
      for (Type type : op->getResultTypes()) {
        EXPECT_FALSE(isa<ComplexType>(type));
      }
      for (Region &region : op->getRegions()) {
        for (Block &block : region) {
          for (BlockArgument argument : block.getArguments()) {
            EXPECT_FALSE(isa<ComplexType>(argument.getType()));
          }
        }
      }
    });
  }

  LogicalResult runBufferConversion(ModuleOp module) {
    PassManager manager(&context);
    manager.addPass(createConvertStableHLOBuffersToHALPass());
    return manager.run(module);
  }

  MLIRContext context;
};

TEST_F(StableHLOBufferComplexTest, SplitsPrivateCallsAndArithmetic) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @scale(%value: complex<f32> {test.argument = "pair"})
          -> (complex<f32> {test.result = "pair"}) attributes {no_inline} {
        %factor = complex.constant [2.0 : f32, -1.0 : f32] : complex<f32>
        %result = complex.mul %value, %factor : complex<f32>
        return %result : complex<f32>
      }
      func.func @run(%real: f32, %imag: f32) -> (f32, f32) {
        %value = complex.create %real, %imag : complex<f32>
        %result = func.call @scale(%value) : (complex<f32>) -> complex<f32>
        %r = complex.re %result : complex<f32>
        %i = complex.im %result : complex<f32>
        return %r, %i : f32, f32
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  checkDecomposition(*module);
  auto scale = module->lookupSymbol<func::FuncOp>("scale");
  ASSERT_TRUE(scale);
  EXPECT_EQ(scale.getFunctionType().getNumInputs(), 2u);
  EXPECT_EQ(scale.getFunctionType().getNumResults(), 2u);
  EXPECT_TRUE(scale->hasAttr("no_inline"));
  ASSERT_EQ(scale.getAllArgAttrs().size(), 2u);
  ASSERT_EQ(scale.getAllResultAttrs().size(), 2u);
  EXPECT_EQ(scale.getAllArgAttrs()[0], scale.getAllArgAttrs()[1]);
  EXPECT_EQ(scale.getAllResultAttrs()[0], scale.getAllResultAttrs()[1]);
  EXPECT_EQ(scale.getArgAttrOfType<StringAttr>(0, "test.argument").getValue(),
            "pair");
  EXPECT_EQ(scale.getResultAttrOfType<StringAttr>(0, "test.result").getValue(),
            "pair");
  for (Type type : scale.getFunctionType().getInputs()) {
    EXPECT_TRUE(type.isF32());
  }
  for (Type type : scale.getFunctionType().getResults()) {
    EXPECT_TRUE(type.isF32());
  }
}

TEST_F(StableHLOBufferComplexTest, SplitsLoopAndBranchValues) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @run(%real: f64, %imag: f64, %end: index, %cond: i1) -> (f64, f64) {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %value = complex.create %real, %imag : complex<f64>
        %result = scf.for %index = %zero to %end step %one
            iter_args(%current = %value) -> complex<f64> {
          %next = scf.if %cond -> complex<f64> {
            scf.yield %current : complex<f64>
          } else {
            %conjugate = complex.conj %current : complex<f64>
            scf.yield %conjugate : complex<f64>
          }
          scf.yield %next : complex<f64>
        }
        cf.cond_br %cond, ^left(%result : complex<f64>), ^right(%value : complex<f64>)
      ^left(%a: complex<f64>):
        cf.br ^merge(%a : complex<f64>)
      ^right(%b: complex<f64>):
        cf.br ^merge(%b : complex<f64>)
      ^merge(%selected: complex<f64>):
        %r = complex.re %selected : complex<f64>
        %i = complex.im %selected : complex<f64>
        return %r, %i : f64, f64
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  checkDecomposition(*module);
  unsigned loops = 0;
  module->walk([&](scf::ForOp loop) {
    ++loops;
    EXPECT_EQ(loop->getNumResults(), 2u);
    EXPECT_TRUE(llvm::all_of(loop->getResultTypes(),
                             [](Type type) { return type.isF64(); }));
  });
  EXPECT_EQ(loops, 1u);
}

TEST_F(StableHLOBufferComplexTest,
       FlattensPrivateTupleBufferValuesAcrossCallsAndControlFlow) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @mutate_tuple(
          %state: tuple<memref<4xi32>, tensor<i32>>)
          -> tuple<memref<4xi32>, tensor<i32>>
          attributes {no_inline, arg_attrs = [{}], res_attrs = [{}]} {
        %buffer = "stablehlo.get_tuple_element"(%state) {index = 0 : i32}
            : (tuple<memref<4xi32>, tensor<i32>>) -> memref<4xi32>
        %zero = arith.constant 0 : index
        %value = memref.load %buffer[%zero] : memref<4xi32>
        memref.store %value, %buffer[%zero] : memref<4xi32>
        %scalar = "stablehlo.get_tuple_element"(%state) {index = 1 : i32}
            : (tuple<memref<4xi32>, tensor<i32>>) -> tensor<i32>
        %result = "stablehlo.tuple"(%buffer, %scalar)
            : (memref<4xi32>, tensor<i32>) ->
                tuple<memref<4xi32>, tensor<i32>>
        return %result : tuple<memref<4xi32>, tensor<i32>>
      }
      func.func private @tensor_tuple(
          %state: tuple<tensor<i32>, tensor<i32>>)
          -> tuple<tensor<i32>, tensor<i32>> attributes {no_inline} {
        return %state : tuple<tensor<i32>, tensor<i32>>
      }
      func.func @run(%input: tensor<4xi32>) -> tensor<4xi32> {
        %buffer = memref.alloc() {iree.stablehlo.buffer} : memref<4xi32>
        %zero_index = arith.constant 0 : index
        %zero = arith.constant 0 : i32
        memref.store %zero, %buffer[%zero_index] : memref<4xi32>
        %scalar = arith.constant dense<0> : tensor<i32>
        %state = "stablehlo.tuple"(%buffer, %scalar)
            : (memref<4xi32>, tensor<i32>) ->
                tuple<memref<4xi32>, tensor<i32>>
        %cond = arith.constant true
        cf.cond_br %cond,
            ^bb1(%state : tuple<memref<4xi32>, tensor<i32>>),
            ^bb2(%state : tuple<memref<4xi32>, tensor<i32>>)
      ^bb1(%true_state: tuple<memref<4xi32>, tensor<i32>>):
        %true_result = func.call @mutate_tuple(%true_state)
            : (tuple<memref<4xi32>, tensor<i32>>) ->
                tuple<memref<4xi32>, tensor<i32>>
        cf.br ^bb3(%true_result : tuple<memref<4xi32>, tensor<i32>>)
      ^bb2(%false_state: tuple<memref<4xi32>, tensor<i32>>):
        %false_result = func.call @mutate_tuple(%false_state)
            : (tuple<memref<4xi32>, tensor<i32>>) ->
                tuple<memref<4xi32>, tensor<i32>>
        cf.br ^bb3(%false_result : tuple<memref<4xi32>, tensor<i32>>)
      ^bb3(%merged_state: tuple<memref<4xi32>, tensor<i32>>):
        %selected_state = scf.if %cond ->
            (tuple<memref<4xi32>, tensor<i32>>) {
          scf.yield %merged_state : tuple<memref<4xi32>, tensor<i32>>
        } else {
          scf.yield %merged_state : tuple<memref<4xi32>, tensor<i32>>
        }
        %returned_buffer = "stablehlo.get_tuple_element"(%selected_state)
            {index = 0 : i32} :
            (tuple<memref<4xi32>, tensor<i32>>) -> memref<4xi32>
        %tensor_state = "stablehlo.tuple"(%scalar, %scalar)
            : (tensor<i32>, tensor<i32>) -> tuple<tensor<i32>, tensor<i32>>
        %ignored_tensor_state = func.call @tensor_tuple(%tensor_state)
            : (tuple<tensor<i32>, tensor<i32>>) ->
                tuple<tensor<i32>, tensor<i32>>
        return %input : tensor<4xi32>
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  ASSERT_TRUE(succeeded(verify(*module)));
  ASSERT_TRUE(succeeded(runBufferConversion(*module)));
  ASSERT_TRUE(succeeded(verify(*module)));

  auto mutate = module->lookupSymbol<func::FuncOp>("mutate_tuple");
  ASSERT_TRUE(mutate);
  ASSERT_EQ(mutate.getFunctionType().getNumInputs(), 2u);
  ASSERT_EQ(mutate.getFunctionType().getNumResults(), 2u);
  EXPECT_TRUE(mutate->hasAttr("no_inline"));
  ASSERT_EQ(mutate.getAllArgAttrs().size(), 2u);
  ASSERT_EQ(mutate.getAllResultAttrs().size(), 2u);
  EXPECT_TRUE(cast<DictionaryAttr>(mutate.getAllArgAttrs()[0]).empty());
  EXPECT_TRUE(cast<DictionaryAttr>(mutate.getAllArgAttrs()[1]).empty());
  EXPECT_TRUE(cast<DictionaryAttr>(mutate.getAllResultAttrs()[0]).empty());
  EXPECT_TRUE(cast<DictionaryAttr>(mutate.getAllResultAttrs()[1]).empty());
  EXPECT_EQ(mutate.getFunctionType().getInput(1),
            RankedTensorType::get({}, IntegerType::get(&context, 32)));

  auto tensorTuple = module->lookupSymbol<func::FuncOp>("tensor_tuple");
  ASSERT_TRUE(tensorTuple);
  ASSERT_EQ(tensorTuple.getFunctionType().getNumInputs(), 1u);
  EXPECT_TRUE(isa<TupleType>(tensorTuple.getFunctionType().getInput(0)));
  EXPECT_TRUE(tensorTuple->hasAttr("no_inline"));

  auto run = module->lookupSymbol<func::FuncOp>("run");
  ASSERT_TRUE(run);
  ASSERT_EQ(run.getFunctionType().getNumInputs(), 1u);
  ASSERT_EQ(run.getFunctionType().getNumResults(), 1u);
  EXPECT_TRUE(isa<RankedTensorType>(run.getFunctionType().getInput(0)));
  EXPECT_TRUE(isa<RankedTensorType>(run.getFunctionType().getResult(0)));
}

TEST_F(StableHLOBufferComplexTest,
       RejectsNonEmptyAttributesOnTupleBufferSignatureBeforeConversion) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @mutate_tuple(
          %state: tuple<memref<4xi32>, tensor<i32>>)
          -> tuple<memref<4xi32>, tensor<i32>>
          attributes {no_inline, arg_attrs = [{test.attr = "keep"}],
                      res_attrs = [{}]} {
        return %state : tuple<memref<4xi32>, tensor<i32>>
      }
      func.func @run(%input: tensor<4xi32>) -> tensor<4xi32> {
        %buffer = memref.alloc() {iree.stablehlo.buffer} : memref<4xi32>
        %scalar = arith.constant dense<0> : tensor<i32>
        %state = "stablehlo.tuple"(%buffer, %scalar)
            : (memref<4xi32>, tensor<i32>) ->
                tuple<memref<4xi32>, tensor<i32>>
        %result = func.call @mutate_tuple(%state)
            : (tuple<memref<4xi32>, tensor<i32>>) ->
                tuple<memref<4xi32>, tensor<i32>>
        return %input : tensor<4xi32>
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  ASSERT_TRUE(succeeded(verify(*module)));
  EXPECT_TRUE(failed(runBufferConversion(*module)));
  bool hasAlloc = false;
  bool hasHALOp = false;
  module->walk([&](Operation *op) {
    hasAlloc |= isa<memref::AllocOp>(op);
    hasHALOp |= isa<IREE::HAL::HALDialect>(op->getDialect());
  });
  EXPECT_TRUE(hasAlloc);
  EXPECT_FALSE(hasHALOp);
}

TEST_F(StableHLOBufferComplexTest, PreservesComplexTensorTypes) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @run(%value: tensor<2xcomplex<f32>>) -> tensor<2xcomplex<f32>> {
        return %value : tensor<2xcomplex<f32>>
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  auto original = module->lookupSymbol<func::FuncOp>("run").getFunctionType();
  checkDecomposition(*module);
  EXPECT_EQ(module->lookupSymbol<func::FuncOp>("run").getFunctionType(),
            original);
}

TEST_F(StableHLOBufferComplexTest, PreservesUnsignedScalarBridges) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @run(%bits: i32) -> ui32 {
        %value = builtin.unrealized_conversion_cast %bits : i32 to ui32
        return %value : ui32
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  checkDecomposition(*module);
  unsigned casts = 0;
  module->walk([&](UnrealizedConversionCastOp) { ++casts; });
  EXPECT_EQ(casts, 1u);
}

TEST_F(StableHLOBufferComplexTest, RejectsExternalScalarAbiBeforeMutation) {
  for (StringRef source : {R"mlir(
         module {
           func.func @public(%value: complex<f32>) -> complex<f32> {
             return %value : complex<f32>
           }
         }
       )mlir",
                           R"mlir(
         module {
           func.func private @external(complex<f64>) -> complex<f64>
         }
       )mlir"}) {
    auto module = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(module);
    unsigned errors = 0;
    ScopedDiagnosticHandler diagnostics(&context, [&](Diagnostic &diagnostic) {
      if (diagnostic.getSeverity() == DiagnosticSeverity::Error) {
        ++errors;
      }
      return success();
    });
    EXPECT_TRUE(failed(verifyComplexScalarSignatures(*module)));
    EXPECT_EQ(errors, 1u);
    EXPECT_TRUE(succeeded(verify(*module)));
    auto func = *module->getOps<func::FuncOp>().begin();
    EXPECT_TRUE(isa<ComplexType>(func.getFunctionType().getInput(0)));
  }
}

TEST_F(StableHLOBufferComplexTest, PreservesCallMetadataAcrossBothConversions) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @helper(%buffer: memref<2xi32>,
          %value: complex<f32> {test.argument = "pair"})
          -> (complex<f32> {test.result = "pair"}) attributes {no_inline} {
        return %value : complex<f32>
      }
      func.func @run(%real: f32, %imag: f32) -> f32 {
        %buffer = memref.alloc() {iree.stablehlo.buffer} : memref<2xi32>
        %value = complex.create %real, %imag : complex<f32>
        %result = func.call @helper(%buffer, %value)
            <{no_inline, arg_attrs = [{}, {test.slot = "arg"}],
              res_attrs = [{test.slot = "result"}]}> {test.call = "keep"}
            : (memref<2xi32>, complex<f32>) -> complex<f32>
        %real_result = complex.re %result : complex<f32>
        return %real_result : f32
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  ASSERT_TRUE(succeeded(runBufferConversion(*module)));
  ASSERT_TRUE(succeeded(verify(*module)));
  auto helper = module->lookupSymbol<func::FuncOp>("helper");
  EXPECT_EQ(helper.getAllArgAttrs().size(), 3u);
  EXPECT_EQ(helper.getAllResultAttrs().size(), 2u);
  unsigned calls = 0;
  module->walk([&](func::CallOp call) {
    ++calls;
    EXPECT_TRUE(call.getNoInline());
    EXPECT_EQ(call->getAttrOfType<StringAttr>("test.call").getValue(), "keep");
    ASSERT_EQ(call.getArgAttrsAttr().size(), 3u);
    ASSERT_EQ(call.getResAttrsAttr().size(), 2u);
    EXPECT_EQ(call.getArgAttrsAttr()[1], call.getArgAttrsAttr()[2]);
    EXPECT_EQ(call.getResAttrsAttr()[0], call.getResAttrsAttr()[1]);
    EXPECT_EQ(cast<DictionaryAttr>(call.getArgAttrsAttr()[1])
                  .getAs<StringAttr>("test.slot")
                  .getValue(),
              "arg");
    EXPECT_EQ(cast<DictionaryAttr>(call.getResAttrsAttr()[0])
                  .getAs<StringAttr>("test.slot")
                  .getValue(),
              "result");
  });
  EXPECT_EQ(calls, 1u);
}

TEST_F(StableHLOBufferComplexTest, RejectsNestedExternalScalarAbi) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @anchor() {
        %buffer = memref.alloc() {iree.stablehlo.buffer} : memref<1xi32>
        return
      }
      module @nested {
        func.func @public(%value: complex<f32>) -> complex<f32> {
          return %value : complex<f32>
        }
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  EXPECT_TRUE(failed(runBufferConversion(*module)));
  auto nested = module->lookupSymbol<ModuleOp>("nested");
  auto function = nested.lookupSymbol<func::FuncOp>("public");
  EXPECT_TRUE(isa<ComplexType>(function.getArgumentTypes()[0]));
  EXPECT_TRUE(succeeded(verify(*module)));
}

TEST_F(StableHLOBufferComplexTest, RejectsComplexIndexedAbiMetadata) {
  for (StringRef source : {R"mlir(
    module {
      func.func private @helper(%value: complex<f32>)
          -> (complex<f32> {iree.abi.tied = 0 : i64}) {
        return %value : complex<f32>
      }
    }
  )mlir",
                           R"mlir(
    module {
      func.func private @helper(%value: complex<f32>) -> complex<f32> {
        return %value : complex<f32>
      }
      func.func @run(%real: f32, %imag: f32) -> f32 {
        %value = complex.create %real, %imag : complex<f32>
        %result = func.call @helper(%value)
            <{res_attrs = [{iree.abi.tied = 0 : i64}]}>
            : (complex<f32>) -> complex<f32>
        %r = complex.re %result : complex<f32>
        return %r : f32
      }
    }
  )mlir"}) {
    auto module = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(module);
    EXPECT_TRUE(failed(verifyComplexScalarSignatures(*module)));
    auto helper = module->lookupSymbol<func::FuncOp>("helper");
    EXPECT_TRUE(isa<ComplexType>(helper.getArgumentTypes()[0]));
    EXPECT_TRUE(succeeded(verify(*module)));
  }
}

} // namespace
} // namespace mlir::iree_compiler::stablehlo
