// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/builtins/ukernel/arch/arm_64/common_arm_64.h"
#include "iree/builtins/ukernel/arch/arm_64/conv_nchwc_arm_64_internal.h"

// NEON+DotProd tile kernel for data-tiled NCHWc convolution (s8 x s8 -> s32).
//
// Operand layouts:
//   input  [N, IC/c0, H, W, c0]
//   filter [OC/k0, IC/c0, FH, FW, k0, c0]
//   output [N, OC/k0, OH, OW, k0]
//
// Computes an output tile of [OW_TILE=6, k0=16] in 24 accumulators.
//
// The filter inner block is [k0, c0] (see conv_nchwc_internal.h) and c0 = 4
// is the SDOT reduction width, so every 16 bytes of it hold 4 output channels
// x 4 input channels: one SDOT operand, loaded with a plain vector load.
//
// For full tiles with stride_w == 1, the 6 input groups of 4 bytes
// are contiguous. Load them with two vector loads and use SDOT by
// element to select the corresponding input group.
// For tails or stride_w != 1, load and broadcast each input group
// separately.
//
// Tile sizes: OW_TILE=6, k0=16, c0=4.
#define OW_TILE 6
#define K0 16
#define C0 4
// Output channels per accumulator and per SDOT filter operand.
#define OC_GROUP 4
#define NUM_OC_GROUPS (K0 / OC_GROUP)

IREE_UK_ATTRIBUTE_ALWAYS_INLINE static inline void
iree_uk_conv_nchwc_tile_s8s8s32_6x16x4_arm_64_dotprod_impl(
    iree_uk_int32_t* IREE_UK_RESTRICT out_ptr,
    const iree_uk_int8_t* IREE_UK_RESTRICT in_ptr,
    const iree_uk_int8_t* IREE_UK_RESTRICT f_ptr,
    const iree_uk_conv_nchwc_params_t* params, iree_uk_index_t ow_count,
    bool contiguous_full_tile) {
  const iree_uk_index_t IC_outer = params->IC_outer;
  const iree_uk_index_t FH = params->FH;
  const iree_uk_index_t FW = params->FW;
  const iree_uk_index_t in_col_stride = (iree_uk_index_t)params->stride_w * C0;

  const iree_uk_index_t in_stride_h = params->input_stride_h;
  const iree_uk_index_t in_stride_ic_outer = params->input_stride_ic_outer;
  const iree_uk_index_t f_stride_fw = (iree_uk_index_t)K0 * C0;
  const iree_uk_index_t f_stride_fh = params->filter_stride_fh;
  const iree_uk_index_t f_stride_ic_outer = params->filter_stride_ic_outer;

  // acc[i][g] lane j holds output[ow + i, OC_GROUP * g + j].
  int32x4_t acc[OW_TILE][NUM_OC_GROUPS];
  IREE_UK_UNROLL for (int i = 0; i < OW_TILE; ++i) {
    IREE_UK_UNROLL for (int g = 0; g < NUM_OC_GROUPS; ++g) {
      if ((params->flags & IREE_UK_FLAG_CONV_NCHWC_ACCUMULATE) &&
          i < ow_count) {
        acc[i][g] = vld1q_s32(out_ptr + i * K0 + g * OC_GROUP);
      } else {
        acc[i][g] = vdupq_n_s32(0);
      }
    }
  }

  for (iree_uk_index_t ic_o = 0; ic_o < IC_outer; ++ic_o) {
    const iree_uk_int8_t* in_ic = in_ptr + ic_o * in_stride_ic_outer;
    const iree_uk_int8_t* f_ic = f_ptr + ic_o * f_stride_ic_outer;

    for (iree_uk_index_t fh = 0; fh < FH; ++fh) {
      const iree_uk_int8_t* in_h = in_ic + fh * in_stride_h;
      const iree_uk_int8_t* f_h = f_ic + fh * f_stride_fh;

      for (iree_uk_index_t fw = 0; fw < FW; ++fw) {
        const iree_uk_int8_t* in_fw = in_h + fw * C0;
        const iree_uk_int8_t* f_fw = f_h + fw * f_stride_fw;

        int8x16_t filter[NUM_OC_GROUPS];
        IREE_UK_UNROLL for (int g = 0; g < NUM_OC_GROUPS; ++g) {
          filter[g] = vld1q_s8(f_fw + g * OC_GROUP * C0);
        }

        if (contiguous_full_tile) {
          int8x16_t in_0123 = vld1q_s8(in_fw);
          int8x8_t in_45 = vld1_s8(in_fw + 4 * C0);
          IREE_UK_UNROLL for (int g = 0; g < NUM_OC_GROUPS; ++g) {
            acc[0][g] = vdotq_laneq_s32(acc[0][g], filter[g], in_0123, 0);
            acc[1][g] = vdotq_laneq_s32(acc[1][g], filter[g], in_0123, 1);
            acc[2][g] = vdotq_laneq_s32(acc[2][g], filter[g], in_0123, 2);
            acc[3][g] = vdotq_laneq_s32(acc[3][g], filter[g], in_0123, 3);
            acc[4][g] = vdotq_lane_s32(acc[4][g], filter[g], in_45, 0);
            acc[5][g] = vdotq_lane_s32(acc[5][g], filter[g], in_45, 1);
          }
        } else {
          IREE_UK_UNROLL for (int i = 0; i < OW_TILE; ++i) {
            if (i < ow_count) {
              // The input group need not be 4-byte aligned.
              iree_uk_int32_t in_group;
              iree_uk_memcpy(&in_group, in_fw + i * in_col_stride,
                             sizeof in_group);
              int8x16_t in_quad = vreinterpretq_s8_s32(vdupq_n_s32(in_group));
              IREE_UK_UNROLL for (int g = 0; g < NUM_OC_GROUPS; ++g) {
                acc[i][g] = vdotq_s32(acc[i][g], filter[g], in_quad);
              }
            }
          }
        }
      }
    }
  }

  IREE_UK_UNROLL for (int i = 0; i < OW_TILE; ++i) {
    if (i < ow_count) {
      IREE_UK_UNROLL for (int g = 0; g < NUM_OC_GROUPS; ++g) {
        vst1q_s32(out_ptr + i * K0 + g * OC_GROUP, acc[i][g]);
      }
    }
  }
}

void iree_uk_conv_nchwc_tile_s8s8s32_6x16x4_arm_64_dotprod(
    void* IREE_UK_RESTRICT output_panel,
    const void* IREE_UK_RESTRICT input_panel,
    const void* IREE_UK_RESTRICT filter_panel,
    const iree_uk_conv_nchwc_params_t* params) {
  IREE_UK_ASSERT(params->ow_count > 0 && params->ow_count <= OW_TILE);
  iree_uk_int32_t* IREE_UK_RESTRICT out_ptr = (iree_uk_int32_t*)output_panel;
  const iree_uk_int8_t* IREE_UK_RESTRICT in_ptr =
      (const iree_uk_int8_t*)input_panel;
  const iree_uk_int8_t* IREE_UK_RESTRICT f_ptr =
      (const iree_uk_int8_t*)filter_panel;
  // Instantiate the full-tile cases with a constant ow_count so that the
  // per-column guards fold away.
  if (params->ow_count == OW_TILE && params->stride_w == 1) {
    iree_uk_conv_nchwc_tile_s8s8s32_6x16x4_arm_64_dotprod_impl(
        out_ptr, in_ptr, f_ptr, params, OW_TILE,
        /*contiguous_full_tile=*/true);
  } else if (params->ow_count == OW_TILE) {
    iree_uk_conv_nchwc_tile_s8s8s32_6x16x4_arm_64_dotprod_impl(
        out_ptr, in_ptr, f_ptr, params, OW_TILE,
        /*contiguous_full_tile=*/false);
  } else {
    iree_uk_conv_nchwc_tile_s8s8s32_6x16x4_arm_64_dotprod_impl(
        out_ptr, in_ptr, f_ptr, params, params->ow_count,
        /*contiguous_full_tile=*/false);
  }
}

#undef OW_TILE
#undef K0
#undef C0
#undef OC_GROUP
#undef NUM_OC_GROUPS
