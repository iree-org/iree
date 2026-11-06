// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Sorted ascending by name, as iree_string_view_compare orders them.
//
// Users are meant to `#define EXPORT_FN` to be able to access the information.
// #define EXPORT_FN(name, target_fn, arg_type, ret_type)

// clang-format off

EXPORT_FN("consolidate_async", iree_stablehlo_io_module_consolidate_async, rr, v)
EXPORT_FN("infeed", iree_stablehlo_io_module_infeed, r, r)
EXPORT_FN("infeed_async", iree_stablehlo_io_module_infeed_async, rrr, r)
EXPORT_FN("outfeed", iree_stablehlo_io_module_outfeed, rr, v)
EXPORT_FN("outfeed_async", iree_stablehlo_io_module_outfeed_async, rrrr, v)
EXPORT_FN("recv", iree_stablehlo_io_module_recv, II, r)
EXPORT_FN("recv_async", iree_stablehlo_io_module_recv_async, IIrr, r)
EXPORT_FN("send", iree_stablehlo_io_module_send, IIr, v)
EXPORT_FN("send_async", iree_stablehlo_io_module_send_async, IIrrr, v)

// clang-format on
