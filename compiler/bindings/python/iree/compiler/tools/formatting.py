# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import string
from collections.abc import Callable, Iterable


def build_map_for_format(
    fmt_strs: Iterable[str], lookup_funcs: dict[str, Callable[[str], str]]
) -> dict[str, str]:
    """
    Build a map for substituting some placeholders in a bunch of format strings.
    The prefix of each placeholder determines a function that is used to
    obtain the value for this placeholder.
    The returned map can be used in string formatting.

    Example:
    # os.environ["MY_VAR"] == "/opt/my_dir"
    fmt_strs = ["the_tool={tool_path_my_tool}", "a_tool={env_MY_VAR}/a_tool"]
    lookup_funcs = {"tool_path_": find_tool, "env_": lambda x: os.environ[x]}
    fmt_map = build_map_for_format(fmt_strs, lookup_funcs)
    # fmt_map == {"tool_path_my_tool": "/bin/my_tool", "env_MY_VAR": "/opt/my_dir"}
    formatted = [fmt_str.format(**fmt_map) for fmt_str in fmt_strs]
    # formatted == ["the_tool=/bin/my_tool", "a_tool=/opt/my_dir/a_tool"]

    Note: Prefixes must not contain ':' or '!', because string.Formatter
    treats these as the start of a format spec or conversion.
    """
    # get placeholders used in format strings
    fmt = string.Formatter()
    placeholders = {
        ph
        for fmt_str in fmt_strs
        for _, ph, _, _ in fmt.parse(fmt_str)
        if ph is not None
    }
    # call lookup functions based on prefixes to get value for placeholders
    map_for_format: dict[str, str] = {}
    for placeholder in placeholders:
        for prefix, lookup_func in lookup_funcs.items():
            if placeholder.startswith(prefix):
                map_for_format[placeholder] = lookup_func(placeholder[len(prefix) :])
                break
        # if no prefix matches -> no entry in map
    return map_for_format
