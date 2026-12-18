# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import json
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
from iree.compiler.exceptions import ImporterNotFoundError
from iree.compiler.importer import Importer, get_importer_from_enum, registry
from iree.compiler.tools.run_iree_opt import create_compile_flags_for
from iree.compiler.tools.run_pass_pipeline import PassPipelineArgBuilder
from iree.core.config import ImportConfig
from iree.core.plugins import create_plugin_manager, hookimpl
from iree.core.result import ImportResult


class StubImporter(Importer):
    """Minimal concrete Importer for exercising the base class.

    Writes a tiny placeholder file to the imported_model path so that
    ``import_model()`` / ``get_model_location()`` checks pass.
    """

    FRAMEWORK = "stub"

    def import_model(
        self,
        model: Any,
        inputs: tuple[Any, ...] | None,
        dynamic_dims: dict[str, dict[int, Any]] | None = None,
    ) -> ImportResult:
        self.imported_model.parent.mkdir(parents=True, exist_ok=True)
        self.imported_model.write_bytes(b"stub-ir")
        return self._build_import_result()


def test_workdir_defaults_to_output_dir(tmp_path: Path) -> None:
    """``workdir`` is optional; omitting it reuses ``output_dir`` for scratch."""
    importer = StubImporter(output_dir=tmp_path)

    assert importer.workdir == tmp_path
    assert importer.output_dir == tmp_path


def test_imported_model_lives_in_output_dir(tmp_path: Path) -> None:
    """``imported_model`` is anchored to ``output_dir``, intermediate IR to ``workdir``."""
    out = tmp_path / "out"
    work = tmp_path / "work"
    out.mkdir()
    work.mkdir()

    importer = StubImporter(output_dir=out, workdir=work)

    assert importer.imported_model.parent == out
    assert importer.ir_before_iree_opt.parent == work


def test_import_config_uses_framework_class_var(tmp_path: Path) -> None:
    importer = StubImporter(output_dir=tmp_path, workdir=None)
    assert importer.import_config == ImportConfig(framework="stub")


def test_import_model_returns_result(tmp_path: Path) -> None:
    """``import_model`` returns the result."""
    importer = StubImporter(output_dir=tmp_path, workdir=None)

    result = importer.import_model(model=None, inputs=None)

    assert result.imported_model == importer.imported_model
    assert result.import_config == ImportConfig(framework="stub")
    assert result.entry_function_name is None
    # Persisting metadata.json is the caller's responsibility.
    assert not ImportResult.metadata_path(tmp_path).exists()


def test_import_result_save_writes_metadata(tmp_path: Path) -> None:
    """``result.save`` writes metadata.json under ``output_dir``."""
    importer = StubImporter(output_dir=tmp_path, workdir=None)
    result = importer.import_model(model=None, inputs=None)

    metadata_path = result.save(tmp_path)

    assert metadata_path == ImportResult.metadata_path(tmp_path)
    assert metadata_path.exists()
    data = json.loads(metadata_path.read_text())
    assert data["imported_model"] == "imported_model.mlirbc"
    assert data["import_config"] == {"framework": "stub"}
    assert "entry_function_name" not in data


def test_import_result_roundtrips_with_load(tmp_path: Path) -> None:
    """Loading the metadata written by an importer reproduces the result."""
    importer = StubImporter(output_dir=tmp_path, workdir=None)
    result = importer.import_model(model=None, inputs=None)
    result.save(tmp_path)

    loaded = ImportResult.load(ImportResult.metadata_path(tmp_path))

    assert loaded == result


def test_build_import_result_asserts_when_model_missing(tmp_path: Path) -> None:
    """Building a result before the artifact exists raises AssertionError."""
    importer = StubImporter(output_dir=tmp_path, workdir=None)

    with pytest.raises(AssertionError):
        importer._build_import_result()


def test_disabling_dumps_restores_bytecode_paths(tmp_path: Path) -> None:
    workdir = tmp_path / "work"
    importer = StubImporter(output_dir=tmp_path, workdir=workdir)

    importer.set_dump_compilation_phases_to(tmp_path / "dumps")
    assert importer.ir_before_iree_opt == workdir / "ir_before_iree_opt.mlir"
    assert importer.imported_model == tmp_path / "imported_model.mlir"

    importer.set_dump_compilation_phases_to(None)
    assert importer.ir_before_iree_opt == workdir / "ir_before_iree_opt.mlirbc"
    assert importer.imported_model == tmp_path / "imported_model.mlirbc"


def test_dump_stage_text_returns_written_path(tmp_path: Path) -> None:
    importer = StubImporter(output_dir=tmp_path)
    importer.set_dump_compilation_phases_to(tmp_path / "dumps")

    destination = importer.dump_stage_text("import", "module {}")

    assert destination == tmp_path / "dumps" / "import.mlir"
    assert destination.read_text() == "module {}"


@pytest.mark.parametrize(
    "elide_weights, print_debug_info",
    [(None, False), (1, False), (None, True)],
)
def test_dump_text_ir_with_unregistered_custom_assembly(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    elide_weights: int | None,
    print_debug_info: bool,
) -> None:
    """Custom TFLite assembly cannot be parsed by iree-opt, even when allowed."""
    source = tmp_path / "tflite.mlir"
    source.write_text(
        """module {
  func.func @main(%arg0: tensor<1xf32>, %arg1: tensor<1xf32>) -> tensor<1xf32> {
    %0 = tfl.add(%arg0, %arg1) <{fused_activation_function = "NONE"}> : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xf32>
    return %0 : tensor<1xf32>
  }
}
"""
    )
    importer = StubImporter(output_dir=tmp_path)
    importer.set_dump_compilation_phases_to(tmp_path / "dumps")
    importer.set_elide_weights(elide_weights)
    importer.set_print_debug_info(print_debug_info)

    destination = importer.dump_stage_ir_file("import.01.tflite-mlir", source)

    assert destination is not None
    assert destination == tmp_path / "dumps" / "import.01.tflite-mlir.mlir"
    assert destination.read_bytes() == source.read_bytes()
    diagnostic = caplog.text
    if elide_weights is not None or print_debug_info:
        assert str(destination) in diagnostic
        assert "dumping options" in diagnostic
        assert "are not applied" in diagnostic
    else:
        assert diagnostic == ""


def test_create_pass_pipeline_arg_builder_simple_builtin_module():
    b = PassPipelineArgBuilder()
    assert str(b.builtin_module("some-iree-pass")) == "builtin.module(some-iree-pass)"

    assert b.get() == "builtin.module(some-iree-pass)"
    assert b.pass_pipeline_arg() == "--pass-pipeline=builtin.module(some-iree-pass)"


def test_create_pass_pipeline_arg_builder_func_func():
    b = PassPipelineArgBuilder()
    assert str(b.func_func("some-func-pass")) == "func.func(some-func-pass)"
    assert b.get() == "func.func(some-func-pass)"
    assert b.pass_pipeline_arg() == "--pass-pipeline=func.func(some-func-pass)"


def test_create_pass_pipeline_arg_builder_with_args():
    b = PassPipelineArgBuilder()
    assert (
        b.with_args("some-pass", {"arg1": "value1", "arg2": None})
        == "some-pass{arg1=value1,arg2}"
    )


def test_create_pass_pipeline_arg_builder_formats_bools_for_llvm():
    b = PassPipelineArgBuilder()
    assert (
        b.with_args("torch-to-iree", {"emit-async-entry-points": True, "x": False})
        == "torch-to-iree{emit-async-entry-points=true,x=false}"
    )


def test_create_pass_pipeline_arg_builder_complex():
    b = PassPipelineArgBuilder()
    b.builtin_module(
        b.func_func(
            b.with_args("canonicalize", {"max-iterations": "1"}),
            "cse",
            "canonicalize",
            "cse",
        ),
        "symbol-dce",
        b.func_func("cse"),
    )
    assert (
        b.get() == "builtin.module(func.func(canonicalize"
        "{max-iterations=1},cse,"
        "canonicalize,cse),"
        "symbol-dce,"
        "func.func(cse))"
    )


def test_create_compile_flags_for() -> None:
    assert create_compile_flags_for(
        print_ir_before_all=True,
        print_ir_after_all=True,
        elide_weights=102,
        dump_pass_pipeline=True,
        print_debug_info=True,
    ) == [
        "--mlir-print-ir-before-all",
        "--mlir-print-ir-after-all",
        "--mlir-print-debuginfo",
        "--mlir-elide-elementsattrs-if-larger=102",
        "--mlir-elide-resource-strings-if-larger=816",
        "--print-pipeline-passes",
    ]

    assert create_compile_flags_for() == []


def test_unknown_importer():
    manager = create_plugin_manager(registry)
    with pytest.raises(ImporterNotFoundError, match="missing"):
        get_importer_from_enum("missing", manager)


def test_duplicate_importer():
    class Plugin:
        @hookimpl
        def add_importer(self):
            return {"example": StubImporter}

    manager = create_plugin_manager(registry)
    manager.register(Plugin())
    manager.register(Plugin())
    with pytest.raises(
        ValueError, match="more than one plugin provides the importer 'example'"
    ):
        get_importer_from_enum("example", manager)


def test_installed_plugin_loads_implementation_only_when_selected(tmp_path):
    info = tmp_path / "sample_plugin-1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: sample-plugin\nVersion: 1\n"
    )
    (info / "entry_points.txt").write_text(
        "[iree.compiler.plugins]\nsample = sample_plugin\n"
    )
    (tmp_path / "sample_plugin.py").write_text(
        textwrap.dedent(
            """\
        from iree.core.plugins import hookimpl

        def create(**kwargs):
            from sample_impl import SampleImporter
            return SampleImporter(**kwargs)

        @hookimpl
        def add_importer():
            return {"sample": create}
        """
        )
    )
    (tmp_path / "sample_impl.py").write_text(
        textwrap.dedent(
            """\
        from iree.compiler.importer import Importer

        class SampleImporter(Importer):
            FRAMEWORK = "sample"

            def import_model(self, model, inputs=None, dynamic_dims=None):
                self.imported_model.write_bytes(model)
                return self._build_import_result()
        """
        )
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """\
        import sys
        from pathlib import Path
        from iree.compiler.importer import get_importer_from_enum
        assert "sample_plugin" not in sys.modules
        factory = get_importer_from_enum("sample")
        assert "sample_plugin" in sys.modules
        assert "sample_impl" not in sys.modules
        importer = factory(output_dir=Path.cwd())
        assert importer.import_model(b"model").import_config.framework == "sample"
        """
            ),
        ],
        cwd=tmp_path,
        check=True,
    )
