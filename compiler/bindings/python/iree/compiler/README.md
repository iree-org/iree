# IREE Python Compiler API

This package provides an API for compiling IREE binaries from common input formats.

## Model importer plugins

An importer package registers its plugin module in its `pyproject.toml`:

```toml
[project.entry-points."iree.compiler.plugins"]
example = "example_package.plugin"
```

The plugin module provides an `add_importer` hook. Its keys are the names
callers pass to `get_importer_from_enum`. Import the framework inside the
factory so that looking up another importer does not load it.

```python
from iree.core.plugins import hookimpl


def create_importer(**kwargs):
    from .importer import ExampleImporter

    return ExampleImporter(**kwargs)


@hookimpl
def add_importer():
    return {"example": create_importer}
```

`ExampleImporter` subclasses `iree.compiler.importer.Importer`. Its
`import_model` method writes the model artifact and returns an
`iree.core.result.ImportResult`.
