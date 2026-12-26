import io
import json
import tempfile
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from detect import main


class TestBatch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "source"
        self.folder.mkdir()
        self.out = Path(tmp.name) / "results"

    def run_batch(self):
        argv = ["detect.py", "--batch", str(self.folder), "--out", str(self.out)]
        self.log = io.StringIO()
        with patch("sys.argv", argv), redirect_stdout(self.log), redirect_stderr(self.log):
            return main()

    @patch("shelfset.shelf_predictor")
    def test_shelfset_default_output(self, predictor):
        predictor.return_value.__enter__.return_value.return_value.tolist.return_value = []
        Image.new("RGB", (100, 100)).save(self.folder / "test.jpg")
        with chdir(self.folder.parent), patch("sys.argv", ["detect.py", "--batch"]), redirect_stdout(io.StringIO()):
            self.assertEqual(main(), 0)
        output = self.out / "shelfset"
        self.assertTrue((output / "test.jpg_boxes.jpg").is_file())
        self.assertTrue((output / "test.jpg_boxes.json").is_file())
        self.assertFalse((output / "batch").exists())

    @patch("shelfset.shelf_predictor")
    def test_empty_directory(self, predictor):
        (self.folder / ".hidden.jpg").touch()
        (self.folder / "notes.txt").touch()
        (self.folder / "nested").mkdir()
        self.assertEqual(self.run_batch(), 0)
        self.assertEqual(list(self.out.iterdir()), [])
        predictor.assert_not_called()

    @patch("shelfset.shelf_predictor")
    def test_batch_continues_after_error(self, predictor):
        predict = predictor.return_value.__enter__.return_value
        predict.return_value.tolist.return_value = [[0, 0, 1, 1, .90, 0]]
        (self.folder / "0.jpg").write_bytes(b"invalid")
        photos = ["regał 1.JPG", "regał 1.png"]
        for name in photos:
            Image.new("RGB", (100, 100)).save(self.folder / name)
        originals = {name: (self.folder / name).read_bytes() for name in photos}
        self.assertEqual(self.run_batch(), 1)
        self.assertIn("0.jpg", self.log.getvalue())
        predictor.assert_called_once()
        self.assertEqual(predict.call_count, 2)
        for name in photos:
            self.assertEqual((self.folder / name).read_bytes(), originals[name])
            self.assertTrue((self.out / f"{name}_boxes.jpg").is_file())
            report = json.loads((self.out / f"{name}_boxes.json").read_text())
            self.assertEqual(report["image"], name)
            self.assertEqual(report["engine"], "shelfset")
            self.assertEqual(report["count"], 1)
        (self.folder / "0.jpg").unlink()
        self.assertEqual(self.run_batch(), 0)
        self.assertEqual(len(list(self.out.iterdir())), 4)

    def test_separate_output_required(self):
        self.out = self.folder
        with self.assertRaises(SystemExit) as error:
            self.run_batch()
        self.assertEqual(error.exception.code, 2)

    @patch("detect.detect_products", return_value=[])
    @patch("detect.load_detector")
    def test_rtdetr18_output(self, load, detect):
        for name in ("a.jpg", "b.jpg"):
            Image.new("RGB", (100, 100)).save(self.folder / name)
        with chdir(self.folder.parent), redirect_stdout(io.StringIO()):
            with patch("sys.argv", ["detect.py", "--batch", "--engine", "rtdetr18"]):
                self.assertEqual(main(), 0)
            load.assert_called_once()
            self.assertEqual(detect.call_count, 2)
            for name in ("a.jpg", "b.jpg"):
                report = self.out / "rtdetr18" / f"{name}_boxes.json"
                self.assertEqual(json.loads(report.read_text())["engine"], "rtdetr18")
                self.assertTrue(report.with_suffix(".jpg").is_file())
            with patch("sys.argv", ["detect.py", "source/a.jpg"]):
                main()
            self.assertTrue((self.out / "rtdetr18/a_boxes.jpg").is_file())
            with patch("sys.argv", ["detect.py", "source/a.jpg", "--out", "other"]):
                main()
            self.assertTrue(Path("other/a_boxes.json").is_file())
