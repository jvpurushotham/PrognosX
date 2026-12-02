"""PrognosX pipelines (Phase 11).

The two pipeline modules have hyphenated file names (`training-pipeline.py`,
`inference-pipeline.py`, as in the README tree), which `import` statements cannot
express. Use `load_pipeline_module("training-pipeline")` from Python code, or run
them with `python -m src.pipelines.training-pipeline` from the command line.
"""
import importlib


def load_pipeline_module(name: str):
    """Import `src.pipelines.<name>` where `name` may contain hyphens."""
    return importlib.import_module(f"src.pipelines.{name}")
