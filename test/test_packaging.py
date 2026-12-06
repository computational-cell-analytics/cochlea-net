"""Check that a non-editable install ships every subpackage and the napari manifest.

CI installs the package in editable mode, which also finds folders that find_packages() leaves out.
"""
import os
import runpy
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


if __name__ == "__main__":
    unittest.main()
