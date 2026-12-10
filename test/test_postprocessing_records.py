import glob
import json
import os
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORDS = os.path.join(REPO_ROOT, "reproducibility", "postprocessing")
METHOD_KEYS = ("correction", "tips", "screen")


class TestPostprocessingRecords(unittest.TestCase):
    """Guard the method file pp1_method.json against the records of the IHC versions <base>_pp1.

    The scripts in scripts/ihc_postprocessing read only the method file. A version with other settings must get a
    new suffix and a new method file.
    """

    def test_ihc_records_have_the_method_settings(self):
        with open(os.path.join(RECORDS, "pp1_method.json")) as f:
            method = json.load(f)
        records = []
        for path in sorted(glob.glob(os.path.join(RECORDS, "*_pp1.json"))):
            with open(path) as f:
                record = json.load(f)
            if record.get("cell_type") == "ihc":
                records.append((os.path.basename(path), record))
        self.assertGreater(len(records), 0)
        for name, record in records:
            with self.subTest(record=name):
                self.assertTrue(record["segmentation_channel"].endswith(f"_{method['name']}"))
                settings = record["method"]["settings"]
                self.assertEqual({key: settings[key] for key in METHOD_KEYS}, {key: method[key] for key in METHOD_KEYS})
                windows = record["method"]["windows_um"]
                self.assertEqual({key: windows[key] for key in method["windows"]}, method["windows"])


if __name__ == "__main__":
    unittest.main()
