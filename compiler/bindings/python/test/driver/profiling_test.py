# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import json

from iree.compiler.profiling import (
    ProfileLevel,
    Profiler,
    _find_mlir_timing_lines,
    mlir_timing_flags,
    profiling_session,
)


def _mlir_report(entries: list[dict]) -> str:
    """Build stderr text shaped like MLIR's JSON timing output."""

    def encode(entry: dict) -> str:
        children = "".join(encode(c) for c in entry.get("passes", []))
        return (
            '{"user": {"duration": %.4f, "percentage": 1.0},'
            ' "wall": {"duration": %.4f, "percentage": 1.0},'
            ' "name": "%s", "passes": [\n%s{}]},\n'
            % (entry["user"], entry["wall"], entry["name"], children)
        )

    body = "".join(encode(e) for e in entries)
    return (
        "some warning from the tool\n"
        "[\n"
        f"{body}"
        '{"wall": {"duration":  -0.5, "percentage": -1.0}, "name": "Rest"},\n'
        '{"wall": {"duration":   1.0, "percentage": 100.0}, "name": "Total"}\n'
        "]\n"
        "a diagnostic printed after the report\n"
    )


def test_find_mlir_timing_lines_spans_the_report():
    lines = ["a warning\n", "[\n", '{"name": "P"}\n', "]\n", "a diagnostic\n"]
    assert _find_mlir_timing_lines(lines) == (1, 3)


def test_find_mlir_timing_lines_without_a_report():
    assert _find_mlir_timing_lines(["just a warning\n"]) is None
    assert _find_mlir_timing_lines(["[\n", "unterminated\n"]) is None
    assert _find_mlir_timing_lines(["]\n"]) is None


def test_find_mlir_timing_lines_takes_the_last_report():
    # iree-opt can print a report per pass manager; the last one is the report
    # for the invocation, and an earlier "[" must not widen the range.
    lines = ["[\n", "]\n", "between\n", "[\n", "]\n"]
    assert _find_mlir_timing_lines(lines) == (3, 4)


def test_find_mlir_timing_lines_rejects_a_trailing_bracket():
    # A bare "[" after the report would otherwise invert the range and be
    # caught only by json.loads("") raising.
    assert _find_mlir_timing_lines(["[\n", "]\n", "[\n"]) is None


def test_regions_nest_and_measure():
    profiler = Profiler(level=ProfileLevel.PASSES)
    with profiler.region("import"):
        with profiler.region("trace"):
            pass
    assert [c.name for c in profiler.root.children] == ["import"]
    assert [c.name for c in profiler.root.children[0].children] == ["trace"]
    assert profiler.root.children[0].wall >= 0.0


def test_disabled_profiler_records_nothing():
    profiler = Profiler(level=ProfileLevel.OFF)
    with profiler.region("import"):
        pass
    assert profiler.root.children == []


def test_mlir_timing_flags_are_only_asked_for_at_the_passes_level(tmp_path):
    assert mlir_timing_flags() == []
    with profiling_session(level=ProfileLevel.PHASES, workdir=tmp_path):
        assert mlir_timing_flags() == []
    with profiling_session(level=ProfileLevel.PASSES, workdir=tmp_path):
        assert mlir_timing_flags() == [
            "--mlir-timing",
            "--mlir-timing-display=tree",
            "--mlir-output-format=json",
        ]
    assert mlir_timing_flags() == []


def test_attach_mlir_timing_parses_passes_and_returns_diagnostics():
    profiler = Profiler(level=ProfileLevel.PASSES)
    text = _mlir_report(
        [
            {
                "name": "'util.func' Pipeline",
                "wall": 3.0,
                "user": 6.0,
                "passes": [{"name": "CanonicalizerPass", "wall": 2.0, "user": 4.0}],
            },
            {"name": "InlinerPass", "wall": 1.0, "user": 1.0},
        ]
    )
    with profiler.region("iree-compile") as node:
        rest = profiler.attach_mlir_timing(text, node)

    # 'Rest' and 'Total' are roll-ups, and the trailing {} terminates a child
    # list; none of them are passes.
    assert [c.name for c in node.children] == ["'util.func' Pipeline", "InlinerPass"]
    assert node.children[0].children[0].name == "CanonicalizerPass"
    assert "some warning from the tool" in rest
    assert "a diagnostic printed after the report" in rest
    assert "util.func" not in rest


def test_attach_mlir_timing_without_a_report_passes_text_through():
    profiler = Profiler(level=ProfileLevel.PASSES)
    assert profiler.attach_mlir_timing("just a warning\n") == "just a warning\n"
    assert profiler.root.children == []


def test_session_writes_the_json_report(tmp_path):
    with profiling_session(
        level=ProfileLevel.PASSES, workdir=tmp_path, name="iree.compiler.driver.compile"
    ) as profiler:
        with profiler.region("iree-compile") as node:
            profiler.attach_mlir_timing(
                _mlir_report([{"name": "InlinerPass", "wall": 1.0, "user": 2.0}]), node
            )

    report = json.loads((tmp_path / "iree_compiler_profile.json").read_text())
    assert report["name"] == "iree.compiler.driver.compile"
    invocation = report["children"][0]
    assert invocation["name"] == "iree-compile"
    assert invocation["children"] == [{"name": "InlinerPass", "wall": 1.0}]


def test_disabled_session_writes_nothing(tmp_path):
    with profiling_session(level=ProfileLevel.OFF, workdir=tmp_path):
        pass
    assert list(tmp_path.iterdir()) == []
