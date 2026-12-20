"""Loads the implementation under test for Week 2.

Modules are loaded explicitly by path and registered in sys.modules, so the
imports inside the test files resolve to the directory you chose with
--impl regardless of sys.path ordering.
"""

import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODULES = ["stats", "im2col", "array_2d"]   # order matters: array_2d needs stats


def _load(name, directory):
    path = os.path.join(directory, f"{name}.py")
    if not os.path.isfile(path):
        raise SystemExit(f"could not find {name}.py in {directory}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def pytest_configure(config):
    impl = config.getoption("--impl") or HERE
    impl = os.path.abspath(impl)
    if not os.path.isdir(impl):
        raise SystemExit(f"--impl directory does not exist: {impl}")
    for name in MODULES:
        _load(name, impl)
