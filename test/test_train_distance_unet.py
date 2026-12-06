import contextlib
import importlib.util
import io
import os
import tempfile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT_PATH = os.path.join(REPO_ROOT, "scripts", "training", "train_distance_unet.py")


def _load_module():
    spec = importlib.util.spec_from_file_location("train_distance_unet", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _add_crops(folder, names):
    os.makedirs(folder, exist_ok=True)
    for name in names:
        for suffix in ("", "_annotations"):
            open(os.path.join(folder, f"{name}{suffix}.tif"), "w").close()


class TestSplitPaths(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.module = _load_module()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def split(self, split, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.module.get_split_paths(self.root, split, **kwargs)

    def names(self, paths):
        return sorted(os.path.splitext(os.path.basename(path))[0] for path in paths)

    def test_split_folders_define_the_split(self):
        train = [f"crop_{i:02d}" for i in range(12)] + ["crop_12_empty"]
        val = ["crop_20", "crop_21_empty"]
        _add_crops(os.path.join(self.root, "train"), train)
        _add_crops(os.path.join(self.root, "val"), val)

        for split, names in (("train", train), ("val", val)):
            images, labels = self.split(split)
            self.assertEqual(self.names(images), sorted(names))
            self.assertEqual(self.names(labels), sorted(f"{name}_annotations" for name in names))

        images, _ = self.split("val", filter_empty=True)
        self.assertEqual(self.names(images), ["crop_20"])

    def test_root_without_split_folders_is_split_at_random(self):
        names = [f"crop_{i:02d}" for i in range(20)]
        _add_crops(os.path.join(self.root, "crops"), names)

        train, _ = self.split("train")
        val, _ = self.split("val")
        self.assertEqual(len(train), int(self.module.TRAIN_FRACTION * len(names)))
        self.assertFalse(set(train) & set(val))
        self.assertEqual(self.names(train + val), names)

    def test_filter_empty_with_separate_folders(self):
        for group in ("a", "b"):
            names = [f"{group}_{i:02d}" for i in range(10)] + [f"{group}_empty"]
            for folder in ("images", "labels"):
                os.makedirs(os.path.join(self.root, folder, group))
                for name in names:
                    open(os.path.join(self.root, folder, group, f"{name}.tif"), "w").close()

        kwargs = {"filter_empty": True, "separate_folders": True}
        train_images, train_labels = self.split("train", **kwargs)
        val_images, val_labels = self.split("val", **kwargs)
        self.assertEqual(len(train_images) + len(val_images), 20)
        self.assertFalse(any("empty" in path for path in train_images + val_images))
        self.assertEqual(self.names(train_images), self.names(train_labels))
        self.assertEqual(self.names(val_images), self.names(val_labels))

    def test_unknown_split(self):
        with self.assertRaises(ValueError):
            self.split("test")


if __name__ == "__main__":
    unittest.main()
