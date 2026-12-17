// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_CODEGEN_DIALECT_CPU_IREECPUENUMS
#define IREE_COMPILER_CODEGEN_DIALECT_CPU_IREECPUENUMS

include "iree/compiler/Codegen/Dialect/CPU/IR/IREECPUDialect.td"
include "mlir/IR/EnumAttr.td"

//===----------------------------------------------------------------------===//
// MMA intrinsic
//===----------------------------------------------------------------------===//

class IREECPU_I32EnumAttr<string name, string summary,
                          list<I32EnumAttrCase> cases>
    : I32EnumAttr<name, summary, cases> {
  let cppNamespace = "::mlir::iree_compiler::IREE::CPU";
  let genSpecializedAttr = 0;
}

// Enum values for CPU MMA (matrix-multiply-accumulate) intrinsics.
//
// The may be "virtual" intrinsics not directly corresponding to a LLVM
// intrinsic. Here are a few possible scenarios where that happens:
//   * The target may lack an intrinsic for some narrow LHS/RHS type like i8,
//     requiring upcasting i8 to i16 and using i16 intrinsics. In that case, the
//     enum here represents a i8 matmul but the lowering creates the cast and
//     i16 matmul combination.
//   * The target may have an intrinsic consuming only a segment of one of its
//     register operands. This is typical on Arm with
//     multiply-accumulate-by-element instructions. Here, we may choose between
//     two approaches:
//     - Either reflect the actual intrinsic 1:1, consuming a fractional
//     register.
//       The advantage is greater flexibility, and only needing one enum value.
//       The downside is reliance on compiler optimization to produce the
//       expected code in the typical case where several such intrinsics
//       collectively use the whole register.
//     - Or have enum values representing a group of such intrinsics,
//     collectively
//       using whole registers. The advantage is ensuring that the generated
//       code is what is expected. The downside is needing several enum values
//       with different tile sizes.
//
// Note that even a scalar multiply-accumulate is technically a matmul
// with MxNxK shape 1x1x1. A vector multiply-accumulate of N lanes can be
// spread along either M (Nx1x1) or N (1xNx1); both orientations are
// useful (different ACC layouts and broadcast directions). We enumerate
// each orientation as its own `MMAIntrinsic` value — see the bit-0
// convention on D below.
//
// Symbolic names are of the form
//
//    MMA_ARCH_MxNxK_ACC_LHS_RHS_FLAVOR
//
// Where:
//    * ARCH denotes the architecture and ISA extension, e.g. X86_AVX512BF16.
//    * MxNxK denotes the matmul shape performed by this intrinsic.
//    * ACC_LHS_RHS denote the element types. The _RHS is omitted when unneeded.
//    * FLAVOR distinguishes intrinsics otherwise agreeing, and/or hints at how
//      the intrinsic is meant to be lowered in case it's not just a direct
//      lowering to the target LLVM intrinsic. For example, for i8 matmul on
//      targets only providing instructions for i32 matmuls, or for f16 matmuls
//      on targets only providing instructions for f32 matmuls, we may need to
//      lower to a cast followed by a matmul on the wider type. This would be
//      indicated by a _CAST_I16 or _CAST_F32 suffix.
//
// Values are 0xABCD where:
// * A denotes the architecture:
//   - 0 is reserved for the None-value.
//   - 1 is x86.
//   - 2 is Arm.
//   - 3 is RISC-V.
// * B denotes the instruction family / ISA extension set.
//   - For x86:
//     - 1 is SSE.
//     - 2 is AVX/AVX2.
//     - 3 is AVX-512.
//   - For Arm:
//     - 1 is NEON.
//     - 2 is SVE/SVE2.
//     - 3 is SME/SME2.
//   - For RISC-V:
//     - 1 is V (RVV).
// * C denotes the element type of the A-matrix (LHS):
//   * 0 = float64 (IEEE754 half precision).
//   * 1 = float32 (IEEE754 half precision).
//   * 2 = float16 (IEEE754 half precision).
//   * 3 = bfloat16 ("Brain" float format, i.e. high half of float32).
//   * 4 = 8-bit float (incl. f8E5M2, f8E4M3FN, etc).
//   * A = 16-bit integer (any signedness).
//   * C = 8-bit integer (any signedness).
// * D enumerates intrinsics sharing the same 0xABC* bits. Bit 0 of D
//   (mask 0x1) marks the M↔N-swapped orientation: each natural/swapped
//   pair occupies two consecutive values, and the swapped sibling of `X`
//   is `X ^ 1`. Neither orientation is fundamental — the cost model picks
//   whichever fits the matmul shape best.
//
def IREECPU_MMA_None : I32EnumAttrCase<"None", 0>;

// X86 AVX/AVX2 + FMA3 (256-bit YMM registers). FMA3 is a separate ISA extension
// from AVX2 itself; these intrinsics lower to `vfmadd...`, so the name includes
// `AVX2_FMA_` and `getMmaIntrinsicRequiredFeatures` requires both `+avx2` and
// `+fma`.
def MMA_X86_AVX2_FMA_1x8x1_F32_F32
    : I32EnumAttrCase<"MMA_X86_AVX2_FMA_1x8x1_F32_F32", 0x1210>;
def MMA_X86_AVX2_FMA_8x1x1_F32_F32
    : I32EnumAttrCase<"MMA_X86_AVX2_FMA_8x1x1_F32_F32", 0x1211>;

// X86 AVX-512 (ZMM registers). Each intrinsic is listed in both its natural
// and M↔N-swapped orientations; the swapped variant has bit 0 of D set.
def MMA_X86_AVX512_1x8x1_F64_F64
    : I32EnumAttrCase<"MMA_X86_AVX512_1x8x1_F64_F64", 0x1300>;
def MMA_X86_AVX512_8x1x1_F64_F64
    : I32EnumAttrCase<"MMA_X86_AVX512_8x1x1_F64_F64", 0x1301>;
def MMA_X86_AVX512_1x16x1_F32_F32
    : I32EnumAttrCase<"MMA_X86_AVX512_1x16x1_F32_F32", 0x1310>;
def MMA_X86_AVX512_16x1x1_F32_F32
    : I32EnumAttrCase<"MMA_X86_AVX512_16x1x1_F32_F32", 0x1311>;
def MMA_X86_AVX512_1x16x1_F32_F16_CASTF32
    : I32EnumAttrCase<"MMA_X86_AVX512_1x16x1_F32_F16_CASTF32", 0x1320>;
def MMA_X86_AVX512_16x1x1_F32_F16_CASTF32
    : I32EnumAttrCase<"MMA_X86_AVX512_16x1x1_F32_F16_CASTF32", 0x1321>;
def MMA_X86_AVX512FP16_1x32x1_F16_F16
    : I32EnumAttrCase<"MMA_X86_AVX512FP16_1x32x1_F16_F16", 0x1322>;
def MMA_X86_AVX512FP16_32x1x1_F16_F16
    : I32EnumAttrCase<"MMA_X86_AVX512FP16_32x1x1_F16_F16", 0x1323>;
def MMA_X86_AVX512BF16_1x16x2_F32_BF16
    : I32EnumAttrCase<"MMA_X86_AVX512BF16_1x16x2_F32_BF16", 0x1330>;
def MMA_X86_AVX512BF16_16x1x2_F32_BF16
    : I32EnumAttrCase<"MMA_X86_AVX512BF16_16x1x2_F32_BF16", 0x1331>;
def MMA_X86_AVX512_1x16x2_I32_I16
    : I32EnumAttrCase<"MMA_X86_AVX512_1x16x2_I32_I16", 0x13A0>;
def MMA_X86_AVX512_16x1x2_I32_I16
    : I32EnumAttrCase<"MMA_X86_AVX512_16x1x2_I32_I16", 0x13A1>;
def MMA_X86_AVX512VNNI_1x16x2_I32_I16
    : I32EnumAttrCase<"MMA_X86_AVX512VNNI_1x16x2_I32_I16", 0x13A2>;
def MMA_X86_AVX512VNNI_16x1x2_I32_I16
    : I32EnumAttrCase<"MMA_X86_AVX512VNNI_16x1x2_I32_I16", 0x13A3>;
def MMA_X86_AVX512_1x16x2_I32_I8_CASTI16
    : I32EnumAttrCase<"MMA_X86_AVX512_1x16x2_I32_I8_CASTI16", 0x13C0>;
def MMA_X86_AVX512_16x1x2_I32_I8_CASTI16
    : I32EnumAttrCase<"MMA_X86_AVX512_16x1x2_I32_I8_CASTI16", 0x13C1>;
def MMA_X86_AVX512VNNI_1x16x2_I32_I8_CASTI16
    : I32EnumAttrCase<"MMA_X86_AVX512VNNI_1x16x2_I32_I8_CASTI16", 0x13C2>;
def MMA_X86_AVX512VNNI_16x1x2_I32_I8_CASTI16
    : I32EnumAttrCase<"MMA_X86_AVX512VNNI_16x1x2_I32_I8_CASTI16", 0x13C3>;
// vpdpbusd: 4-byte K dot-product, asymmetric (LHS unsigned, RHS signed in
// the natural orientation; swapped in the sibling, with arg-routing
// reversed at lowering). IR storage is signless `i8`; the signedness
// distinction lives on the encoding's `element_types`.
def MMA_X86_AVX512VNNI_1x16x4_I32_UI8_I8
    : I32EnumAttrCase<"MMA_X86_AVX512VNNI_1x16x4_I32_UI8_I8", 0x13C4>;
def MMA_X86_AVX512VNNI_16x1x4_I32_I8_UI8
    : I32EnumAttrCase<"MMA_X86_AVX512VNNI_16x1x4_I32_I8_UI8", 0x13C5>;
// vpdpwssd-based i8 matmul on a full 16x16x2 tile. Unlike the 1x16x2 / 16x1x2
// CASTI16 variants — which process one M (or N) row per intrinsic and pay an
// i8->i16 widen + broadcast per row — this consumes whole 16x2 i8 panels:
// one `vpmovsxbw` widen per panel, 4 `vpshufd` + 4 128-bit-block broadcasts to
// fan the panels across the 4x4 grid, then 16 `vpdpwssd`. This mirrors the
// mmt4d ukernel's hot loop. The 16x16 ACC tile is not row-major: it uses a
// custom TileSwizzle (see `getIntrinsicSwizzle`). Square shape + identical
// LHS/RHS types make it self-symmetric, so it has no M<->N-swapped sibling.
def MMA_X86_AVX512VNNI_16x16x2_I32_I8_CASTI16
    : I32EnumAttrCase<"MMA_X86_AVX512VNNI_16x16x2_I32_I8_CASTI16", 0x13C6>;

// AArch64 SVE `fmla` (f32, f32): N×1×1 or 1×N×1 matmul tile; N is a scalable
// vector of 4 f32 lanes per 128-bit chunk (see `ArmSveVLIn128bitUnits`).
def MMA_ARM_SVE_FMLA_1x4VLx1_F32_F32
    : I32EnumAttrCase<"MMA_ARM_SVE_FMLA_1x4VLx1_F32_F32", 0x2210>;
def MMA_ARM_SVE_FMLA_4VLx1x1_F32_F32
    : I32EnumAttrCase<"MMA_ARM_SVE_FMLA_4VLx1x1_F32_F32", 0x2211>;

// RISC-V V `vfmacc.vf` (f32, f32). 1x8VLsx1 or swapped 8VLsx1x1.
// 8VLs = LMUL=4; lane count is DataTiledMMAAttr.vlen/8. Requires +v.
def MMA_RISCV_V_VFMACC_1x8VLsx1_F32_F32
    : I32EnumAttrCase<"MMA_RISCV_V_VFMACC_1x8VLsx1_F32_F32", 0x3110>;
def MMA_RISCV_V_VFMACC_8VLsx1x1_F32_F32
    : I32EnumAttrCase<"MMA_RISCV_V_VFMACC_8VLsx1x1_F32_F32", 0x3111>;

// RISC-V V `vfmacc.vf` (f16, f16): a 1x8VLsx1 matmul tile, or 8VLsx1x1 in the
// M<->N-swapped orientation. `8VLs` is 8 f16 elements per 64-bit vector-length
// unit, i.e. one LMUL=2 register group, and s stands for static. The LHS is a
// scalar broadcast out of an FP register (`.vf` variant), not a vector operand.
// Requires Zvfh for native half-precision arithmetic.
def MMA_RISCV_V_VFMACC_1x8VLsx1_F16_F16
    : I32EnumAttrCase<"MMA_RISCV_V_VFMACC_1x8VLsx1_F16_F16", 0x3120>;
def MMA_RISCV_V_VFMACC_8VLsx1x1_F16_F16
    : I32EnumAttrCase<"MMA_RISCV_V_VFMACC_8VLsx1x1_F16_F16", 0x3121>;

// RISC-V V `vfwmacc.vf` (f16×f16→f32). Lane count is vlen/8. The vector
// operand stays f16 (LMUL=2) and the accumulator is f32 (LMUL=4).
// Requires +zvfh.
def MMA_RISCV_V_VFWMACC_1x8VLsx1_F32_F16
    : I32EnumAttrCase<"MMA_RISCV_V_VFWMACC_1x8VLsx1_F32_F16", 0x3122>;
def MMA_RISCV_V_VFWMACC_8VLsx1x1_F32_F16
    : I32EnumAttrCase<"MMA_RISCV_V_VFWMACC_8VLsx1x1_F32_F16", 0x3123>;

// Zvfhmin f16×f16→f32: extf the vector operand, then f32 vfmacc.vf. The
// widened vector is LMUL=4. Requires +zvfhmin. +zvfh uses vfwmacc.vf.
def MMA_RISCV_V_VFMACC_1x8VLsx1_F32_F16_CASTF32
    : I32EnumAttrCase<"MMA_RISCV_V_VFMACC_1x8VLsx1_F32_F16_CASTF32", 0x3124>;
def MMA_RISCV_V_VFMACC_8VLsx1x1_F32_F16_CASTF32
    : I32EnumAttrCase<"MMA_RISCV_V_VFMACC_8VLsx1x1_F32_F16_CASTF32", 0x3125>;

// Zvfhmin f16×f16→f16. The accumulator is widened to f32 for vfmacc.vf and
// narrowed after the MAC. Requires +zvfhmin. +zvfh uses native f16 vfmacc.
def MMA_RISCV_V_VFMACC_1x8VLsx1_F16_F16_WIDENF32
    : I32EnumAttrCase<"MMA_RISCV_V_VFMACC_1x8VLsx1_F16_F16_WIDENF32", 0x3126>;
def MMA_RISCV_V_VFMACC_8VLsx1x1_F16_F16_WIDENF32
    : I32EnumAttrCase<"MMA_RISCV_V_VFMACC_8VLsx1x1_F16_F16_WIDENF32", 0x3127>;

// RISC-V V `vfwmaccbf16.vf` (bf16×bf16→f32). Lane count is vlen/8. The vector
// operand stays bf16 (LMUL=2) and the accumulator is f32 (LMUL=4).
// Requires +zvfbfwma.
def MMA_RISCV_V_VFWMACCBF16_1x8VLsx1_F32_BF16
    : I32EnumAttrCase<"MMA_RISCV_V_VFWMACCBF16_1x8VLsx1_F32_BF16", 0x3130>;
def MMA_RISCV_V_VFWMACCBF16_8VLsx1x1_F32_BF16
    : I32EnumAttrCase<"MMA_RISCV_V_VFWMACCBF16_8VLsx1x1_F32_BF16", 0x3131>;

// RISC-V V signed i8×i8→i32 via i16 `vwmacc.vx`. Lane count is vlen/8.
// Sign-extend the scalar and vector operands to i16 (LMUL=2 for the vector);
// the widening MAC accumulates into i32 (LMUL=4). Requires +v.
def MMA_RISCV_V_VWMACC_1x8VLsx1_I32_I8_CASTI16
    : I32EnumAttrCase<"MMA_RISCV_V_VWMACC_1x8VLsx1_I32_I8_CASTI16", 0x31C0>;
def MMA_RISCV_V_VWMACC_8VLsx1x1_I32_I8_CASTI16
    : I32EnumAttrCase<"MMA_RISCV_V_VWMACC_8VLsx1x1_I32_I8_CASTI16", 0x31C1>;

// Architecture-agnostic, type-polymorphic generic-scalar fallback. Tile
// shape is 1×1×1, lowering is a single `vector.contract` over the
// unrolled (`intrinsics_m`, `intrinsics_n`, `intrinsics_k`) tile. Unlike
// every other `MMAIntrinsic` value this does *not* pin down (LHS, RHS,
// ACC) element types; those live on the `DataTiledMMAAttr`'s
// `lhs_type` / `rhs_type` / `acc_type` parameters. The cost model picks
// it only when no element-type-specific intrinsic on the target matches
// the encoding's element types.
//
// Two enum cases, one per cost-model register-budget: 8 (32-bit ISAs) or
// 16 (64-bit ISAs). One element of any width occupies one register (a
// GPR or lane 0 of a SIMD register, depending on what LLVM picks) — the
// architectural register file isn't modeled. The budget is encoded in
// the low byte: bits 8..15 = 0xF0 (generic), bits 0..7 = budget.
def MMA_GENERIC_SCALAR_1x1x1_REG8
    : I32EnumAttrCase<"MMA_GENERIC_SCALAR_1x1x1_REG8", 0xF008>;
def MMA_GENERIC_SCALAR_1x1x1_REG16
    : I32EnumAttrCase<"MMA_GENERIC_SCALAR_1x1x1_REG16", 0xF010>;

def IREECPU_MMAIntrinsic
    : IREECPU_I32EnumAttr<
          "MMAIntrinsic", "Descriptor for different MMA intrinsics",
          [IREECPU_MMA_None,

           // X86 AVX/AVX2 + FMA
           MMA_X86_AVX2_FMA_1x8x1_F32_F32, MMA_X86_AVX2_FMA_8x1x1_F32_F32,

           // X86 AVX-512
           MMA_X86_AVX512_1x8x1_F64_F64, MMA_X86_AVX512_8x1x1_F64_F64,
           MMA_X86_AVX512_1x16x1_F32_F32, MMA_X86_AVX512_16x1x1_F32_F32,
           MMA_X86_AVX512_1x16x1_F32_F16_CASTF32,
           MMA_X86_AVX512_16x1x1_F32_F16_CASTF32,
           MMA_X86_AVX512FP16_1x32x1_F16_F16, MMA_X86_AVX512FP16_32x1x1_F16_F16,
           MMA_X86_AVX512BF16_1x16x2_F32_BF16,
           MMA_X86_AVX512BF16_16x1x2_F32_BF16, MMA_X86_AVX512_1x16x2_I32_I16,
           MMA_X86_AVX512_16x1x2_I32_I16, MMA_X86_AVX512VNNI_1x16x2_I32_I16,
           MMA_X86_AVX512VNNI_16x1x2_I32_I16,
           MMA_X86_AVX512_1x16x2_I32_I8_CASTI16,
           MMA_X86_AVX512_16x1x2_I32_I8_CASTI16,
           MMA_X86_AVX512VNNI_1x16x2_I32_I8_CASTI16,
           MMA_X86_AVX512VNNI_16x1x2_I32_I8_CASTI16,
           MMA_X86_AVX512VNNI_1x16x4_I32_UI8_I8,
           MMA_X86_AVX512VNNI_16x1x4_I32_I8_UI8,
           MMA_X86_AVX512VNNI_16x16x2_I32_I8_CASTI16,

           // Arm SVE
           MMA_ARM_SVE_FMLA_1x4VLx1_F32_F32, MMA_ARM_SVE_FMLA_4VLx1x1_F32_F32,

           // RISC-V V
           MMA_RISCV_V_VFMACC_1x8VLsx1_F32_F32,
           MMA_RISCV_V_VFMACC_8VLsx1x1_F32_F32,
           MMA_RISCV_V_VFMACC_1x8VLsx1_F16_F16,
           MMA_RISCV_V_VFMACC_8VLsx1x1_F16_F16,
           MMA_RISCV_V_VFWMACC_1x8VLsx1_F32_F16,
           MMA_RISCV_V_VFWMACC_8VLsx1x1_F32_F16,
           MMA_RISCV_V_VFMACC_1x8VLsx1_F32_F16_CASTF32,
           MMA_RISCV_V_VFMACC_8VLsx1x1_F32_F16_CASTF32,
           MMA_RISCV_V_VFMACC_1x8VLsx1_F16_F16_WIDENF32,
           MMA_RISCV_V_VFMACC_8VLsx1x1_F16_F16_WIDENF32,
           MMA_RISCV_V_VFWMACCBF16_1x8VLsx1_F32_BF16,
           MMA_RISCV_V_VFWMACCBF16_8VLsx1x1_F32_BF16,
           MMA_RISCV_V_VWMACC_1x8VLsx1_I32_I8_CASTI16,
           MMA_RISCV_V_VWMACC_8VLsx1x1_I32_I8_CASTI16,

           // Architecture-agnostic generic-scalar fallback (type-polymorphic).
           MMA_GENERIC_SCALAR_1x1x1_REG8, MMA_GENERIC_SCALAR_1x1x1_REG16]>;

//===----------------------------------------------------------------------===//
// CPU Lowering Pipelines
//===----------------------------------------------------------------------===//

def IREECPU_LP_Default : I32EnumAttrCase<"Default", 0>;
def IREECPU_LP_DoubleTilingExpert : I32EnumAttrCase<"DoubleTilingExpert", 1>;
def IREECPU_LP_ConvTileAndDecomposeExpert
    : I32EnumAttrCase<"ConvTileAndDecomposeExpert", 2>;
def IREECPU_LP_Mmt4dTilingExpert : I32EnumAttrCase<"Mmt4dTilingExpert", 3>;
def IREECPU_LP_BufferOpsTileAndVectorize
    : I32EnumAttrCase<"BufferOpsTileAndVectorize", 4>;
def IREECPU_LP_DataTiling : I32EnumAttrCase<"DataTiling", 5>;
def IREECPU_LP_LinalgExtTileAndVectorize
    : I32EnumAttrCase<"LinalgExtTileAndVectorize", 6>;

def IREECPU_LoweringPipeline : IREECPU_I32EnumAttr<"LoweringPipeline",
    "LLVMCPU lowering pipeline identifier", [
      IREECPU_LP_Default, IREECPU_LP_DoubleTilingExpert,
      IREECPU_LP_ConvTileAndDecomposeExpert, IREECPU_LP_Mmt4dTilingExpert,
      IREECPU_LP_BufferOpsTileAndVectorize, IREECPU_LP_DataTiling,
      IREECPU_LP_LinalgExtTileAndVectorize
    ]>;

#endif // IREE_COMPILER_CODEGEN_DIALECT_CPU_IREECPUENUMS
