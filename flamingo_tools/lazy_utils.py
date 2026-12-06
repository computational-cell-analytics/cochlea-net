"""@private
"""
import importlib
import sys
from typing import Callable, Dict, List, Tuple


def lazy_exports(package: str, exports: Dict[str, str]) -> Tuple[Callable, Callable, List[str]]:
    """Export names of submodules from a package, and import a submodule only at the first access of a name.

    A package re-exports names for a short import path. An eager import of each submodule loads all of their
    dependencies, e.g. torch, at the import of any module of the package, also of a console script.

    Args:
        package: The name of the package, `__name__` in its `__init__.py`.
        exports: The submodule of each exported name, relative to the package, e.g. {"export_marker": ".marker"}.

    Returns:
        The module functions `__getattr__` and `__dir__` of PEP 562, and `__all__`.
    """
    def __getattr__(name):
        if name not in exports:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        value = getattr(importlib.import_module(exports[name], package), name)
        setattr(sys.modules[package], name, value)
        return value

    def __dir__():
        return sorted(set(vars(sys.modules[package])) | set(exports))

    return __getattr__, __dir__, list(exports)
