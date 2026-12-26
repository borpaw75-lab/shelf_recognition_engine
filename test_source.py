import io
import json
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import detect
from prepare_source import prepare_source, source_names


class TestSource(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(chdir(root))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.folder = Path("input")
        self.folder.mkdir()
        self.target = Path("source")
        for i in range(10):
            Image.new("RGB", (50, 50), (i * 20, 0, 0)).save(self.folder / f"shelf{i}.JPEG")

    def test_prepare_is_repeatable_and_keeps_bytes(self):
        (self.folder / ".hidden.jpg").touch()
        (self.folder / "notes.txt").touch()
        (self.folder / "other").mkdir()
        prepare_source()
        mapping = source_names(self.target)
        self.assertEqual(list(mapping), [f"img{i:05}.jpeg" for i in range(1, 11)])
        self.assertNotEqual(list(mapping.values()), sorted(mapping.values()))
        for name, original in mapping.items():
            self.assertEqual((self.target / name).read_bytes(), (self.folder / original).read_bytes())
        prepare_source()
        self.assertEqual(mapping, source_names(self.target))
        prepare_source(seed=7)
        self.assertNotEqual(mapping, source_names(self.target))
        (self.folder / "shelf2.JPEG").unlink()
        prepare_source()
        self.assertEqual(len(source_names(self.target)), 9)

    def test_preserve_source_on_error(self):
        prepare_source()
        mapping = source_names(self.target)
        with patch("prepare_source.shutil.copyfile", side_effect=OSError("disk full")):
            prepare_source()
            with self.assertRaises(OSError):
                prepare_source(seed=7)
        self.assertEqual(mapping, source_names(self.target))
        extra = self.target / "notes.txt"
        extra.write_text("zachowaj")
        with self.assertRaises(ValueError):
            prepare_source()
        self.assertEqual(extra.read_text(), "zachowaj")
        extra.unlink()
        changed = self.target / "img00001.jpeg"
        changed.write_bytes(b"edited")
        with self.assertRaises(ValueError):
            prepare_source()
        self.assertEqual(changed.read_bytes(), b"edited")

    @patch("shelfset.shelf_predictor")
    def test_fixed_split_survives_prepare_and_refresh(self, predictor):
        from train import split_samples
        prepare_source()
        manifest = self.target / ".source.json"
        data = json.loads(manifest.read_text())
        for row, split in zip(data["files"].values(), ["train"] * 6 + ["val"] * 2 + ["test"] * 2):
            row["split"] = split
        manifest.write_text(json.dumps(data))
        Image.new("RGB", (50, 50), "white").save(self.folder / "outside.png")
        prepare_source()
        self.assertEqual(json.loads(manifest.read_text()), data)
        predictor.return_value.__enter__.return_value.return_value.tolist.return_value = [
            [.3, .2, .7, .9, .88, 0]]
        folder = Path("training")
        for _ in range(2):
            with patch("sys.argv", ["detect.py", "--batch", "--dataset", str(folder), "--refresh"]):
                self.assertEqual(detect.main(), 0)
            train, val, _ = split_samples(folder)
            test = json.loads((folder / "test.json").read_text())
            self.assertEqual((len(train), len(val), len(test["images"])), (6, 2, 2))
            self.assertTrue({p for p, _ in train + val}.isdisjoint(
                folder / im["file_name"] for im in test["images"]))
        with self.assertRaises(ValueError):
            split_samples(folder, "shelf")
        test["annotations"][0]["verified"] = True
        (folder / "test.json").write_text(json.dumps(test))
        with self.assertRaises(ValueError):
            from dataset import check_refresh
            check_refresh(folder)
        prepare_source(all_input=True)
        self.assertEqual(len(source_names(self.target)), 11)

    @patch("shelfset.shelf_predictor")
    def test_export_from_source_skips_original_reference(self, predictor):
        prepare_source()
        mapping = source_names(self.target)
        Path("training").mkdir()
        Path("training/reference.json").write_text('{"shelf2.JPEG": []}')
        predictor.return_value.__enter__.return_value.return_value.tolist.return_value = [
            [.3, .2, .7, .9, .88, 0]]
        with patch("sys.argv", ["detect.py", "--batch", "--dataset", "dataset"]):
            self.assertEqual(detect.main(), 0)
        data = json.loads(Path("dataset/train.json").read_text())
        self.assertEqual(len(data["images"]), 9)
        for item in data["images"]:
            self.assertNotEqual(item["original_name"], "shelf2.JPEG")
            self.assertEqual(mapping[item["source_name"]], item["original_name"])
        self.assertFalse(Path("results").exists())
