"""Check that a non-editable install ships every subpackage and the napari manifest.

CI installs the package in editable mode, which also finds folders that find_packages() leaves out.
"""
import importlib
import os
import runpy
import subprocess
import sys
import unittest
from unittest import mock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _setup_kwargs():
    # setup.py resolves its paths relative to the working directory.
    cwd = os.getcwd()
    os.chdir(REPO_ROOT)
    try:
        with mock.patch("setuptools.setup") as setup:
            runpy.run_path(os.path.join(REPO_ROOT, "setup.py"))
    finally:
        os.chdir(cwd)
    return setup.call_args.kwargs


class TestPackaging(unittest.TestCase):
    def test_every_source_folder_is_a_package(self):
        packages = set(_setup_kwargs()["packages"])
        source_folders = set()
        for root, dirs, files in os.walk(os.path.join(REPO_ROOT, "flamingo_tools")):
            dirs[:] = [name for name in dirs if name != "__pycache__"]
            if any(name.endswith(".py") for name in files):
                source_folders.add(os.path.relpath(root, REPO_ROOT).replace(os.sep, "."))
        self.assertEqual(sorted(source_folders - packages), [])

    def test_napari_manifest_is_package_data(self):
        self.assertIn("napari.yaml", _setup_kwargs()["package_data"]["flamingo_tools"])


# The packages that re-export names of their submodules.
EXPORTING_PACKAGES = [
    "flamingo_tools", "flamingo_tools.segmentation", "flamingo_tools.training", "flamingo_tools.postprocessing",
    "flamingo_tools.export_data",
]


class TestLazyExports(unittest.TestCase):
    def test_package_import_loads_no_heavy_dependency(self):
        heavy = ["torch", "torch_em", "napari", "pybdv", "networkx", "elf.parallel", "skimage"]
        code = (
            f"import sys; import {', '.join(EXPORTING_PACKAGES)}; "
            f"print(','.join(m for m in {heavy!r} if m in sys.modules))"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.strip(), "")

    def test_every_exported_name_resolves(self):
        for name in EXPORTING_PACKAGES:
            package = importlib.import_module(name)
            for export in package._EXPORTS:
                self.assertTrue(callable(getattr(package, export)), f"{name}.{export}")
            self.assertTrue(set(package._EXPORTS) <= set(dir(package)))

    def test_submodule_is_not_shadowed(self):
        import flamingo_tools.segmentation.gridsearch as gridsearch

        self.assertTrue(hasattr(gridsearch, "gridsearch_watershed_params"))


if __name__ == "__main__":
    unittest.main()
