# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception


import pytest
from iree.compiler.tools.formatting import build_map_for_format


def test_placeholder_with_matching_prefix():
    fmt_map = build_map_for_format(
        ["{env_HOME}/bin/tool"], {"env_": lambda x: f"value_of_{x}"}
    )
    assert fmt_map == {"env_HOME": "value_of_HOME"}


def test_result_is_usable_for_formatting():
    fmt_strs = ["{env_ROOT}/bin/{tool_compile}", "{tool_link} --flag"]
    lookup_funcs = {
        "env_": lambda x: {"ROOT": "/opt/root"}[x],
        "tool_": lambda x: f"iree-{x}",
    }
    fmt_map = build_map_for_format(fmt_strs, lookup_funcs)
    assert [s.format(**fmt_map) for s in fmt_strs] == [
        "/opt/root/bin/iree-compile",
        "iree-link --flag",
    ]


def test_no_placeholders():
    calls: list[str] = []
    fmt_map = build_map_for_format(
        ["/usr/bin/tool", ""], {"env_": lambda x: calls.append(x) or x}
    )
    assert fmt_map == {}
    assert calls == []


def test_empty_input():
    assert build_map_for_format([], {"env_": lambda x: x}) == {}


def test_escaped_braces_are_not_placeholders():
    fmt_str = "{{env_NOT_A_PLACEHOLDER}}"
    fmt_map = build_map_for_format([fmt_str], {"env_": lambda x: x})
    assert fmt_map == {}
    assert fmt_str.format(**fmt_map) == "{env_NOT_A_PLACEHOLDER}"


def test_placeholder_without_matching_prefix_is_omitted():
    fmt_map = build_map_for_format(
        ["{env_A} {other} {}"], {"env_": lambda x: x.lower()}
    )
    assert fmt_map == {"env_A": "a"}


def test_prefix_must_match_at_start():
    fmt_map = build_map_for_format(["{my_env_A}"], {"env_": lambda x: x})
    assert fmt_map == {}


def test_prefix_is_stripped_before_lookup():
    seen: list[str] = []

    def lookup(name: str) -> str:
        seen.append(name)
        return "x"

    build_map_for_format(["{env_SOME_VAR}"], {"env_": lookup})
    assert seen == ["SOME_VAR"]


def test_placeholder_equal_to_prefix_looks_up_empty_name():
    fmt_map = build_map_for_format(["{env_}"], {"env_": lambda x: f"<{x}>"})
    assert fmt_map == {"env_": "<>"}


def test_format_spec_and_conversion_are_not_part_of_placeholder():
    fmt_map = build_map_for_format(["{env_A:>5}", "{env_B!r}"], {"env_": lambda x: x})
    assert fmt_map == {"env_A": "A", "env_B": "B"}


def test_duplicate_placeholders_are_looked_up_once():
    calls: list[str] = []

    def lookup(name: str) -> str:
        calls.append(name)
        return name

    fmt_map = build_map_for_format(
        ["{env_A}/{env_A}", "{env_A}", "{env_B}"], {"env_": lookup}
    )
    assert fmt_map == {"env_A": "A", "env_B": "B"}
    assert sorted(calls) == ["A", "B"]


def test_first_matching_prefix_wins():
    lookup_funcs = {
        "env_": lambda x: f"short:{x}",
        "env_long_": lambda x: f"long:{x}",
    }
    fmt_map = build_map_for_format(["{env_long_X}"], lookup_funcs)
    assert fmt_map == {"env_long_X": "short:long_X"}


def test_lookup_error_propagates():
    def lookup(name: str) -> str:
        raise KeyError(name)

    with pytest.raises(KeyError, match="MISSING"):
        build_map_for_format(["{env_MISSING}"], {"env_": lookup})


def test_accepts_any_iterable():
    fmt_map = build_map_for_format(
        (s for s in ["{env_A}", "{env_B}"]), {"env_": lambda x: x}
    )
    assert fmt_map == {"env_A": "A", "env_B": "B"}
