import io
import json
import tempfile
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import detect
import train
from prepare_source import prepare_source


class TestEngines(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(chdir(folder))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.current = Path(folder) / "models/rtdetr18"
        self.enterContext(patch("train.PRODUCT_MODEL", self.current))
        self.enterContext(patch("detect.PRODUCT_MODEL", self.current))

    def test_training_and_detection_defaults(self):
        for engine, repo in [("rtdetr18", "PekingU/rtdetr_r18vd")]:
            folder = self.current.with_name(engine)
            folder.mkdir(parents=True)
            with patch("sys.argv", ["train.py", "training", "--engine", engine]), patch("train.train") as run:
                train.main()
                args = run.call_args.args[0]
                self.assertEqual((args.model, args.size, args.engine), (repo, 896, engine))
            with patch("sys.argv", ["detect.py", "--batch", "--engine", engine]), patch("detect.process_batch") as run:
                detect.main()
                args = run.call_args.args[0]
                self.assertEqual((args.out, args.model, args.threshold), (Path("results") / engine, repo, .35))
                (folder / "config.json").touch()
                detect.main()
                args = run.call_args.args[0]
                self.assertEqual((args.model, args.threshold), (str(folder), .15))

    def test_separate_promotion_and_backups(self):
        def write_model(folder, value):
            folder.mkdir(parents=True, exist_ok=True)
            for name in ("config.json", "model.safetensors", "preprocessor_config.json", "training.json"):
                (folder / name).write_text(value)

        for engine in ("rtdetr18",):
            target = self.current.with_name(engine)
            target.mkdir(parents=True)
            (target / ".DS_Store").touch()
            for version in (1, 2, 3):
                write_model(Path("temp"), f"{engine}{version}")
                with patch("train.saved_score", side_effect=[.8, .7]) as score:
                    self.assertTrue(train.promote_best(Path("temp"), "cpu", [object()], engine))
                    self.assertEqual(score.call_count, 1 if version == 1 else 2)
                    self.assertTrue(all(call.args[-1] == engine for call in score.call_args_list))
        for engine in ("rtdetr18",):
            backup, = Path("models/backups").glob(engine + "_*")
            self.assertEqual((backup / "model.safetensors").read_text(), engine + "2")
            self.assertEqual((self.current.with_name(engine) / "model.safetensors").read_text(), engine + "3")

    def test_architecture_check(self):
        from transformers import RTDetrConfig

        config = RTDetrConfig()
        with self.assertRaises(ValueError):
            detect.check_architecture("rtdetr18", config)
        config.backbone_config.depths = [2, 2, 2, 2]
        detect.check_architecture("rtdetr18", config)
        with self.assertRaises(ValueError):
            detect.check_architecture("unknown_engine", config)

    @patch("detect.detect_products", return_value=[])
    @patch("detect.load_detector")
    def test_split_results(self, load, predict):
        Path("input").mkdir()
        for i in range(3):
            Image.new("RGB", (20, 20), (0, i * 75, 0)).save(f"input/{i}.png")
        prepare_source()
        manifest = Path("source/.source.json")
        data = json.loads(manifest.read_text())
        for record, split in zip(data["files"].values(), ["train", "val", "test"]):
            record["split"] = split
        manifest.write_text(json.dumps(data))
        for engine in detect.BASE_MODELS:
            for split in ("val", "test", "all"):
                with patch("sys.argv", ["detect.py", "--batch", "--engine", engine, "--split", split]):
                    self.assertEqual(detect.main(), 0)
                reports = [json.loads(p.read_text()) for p in (Path("results") / engine / split).glob("*.json")]
                expected = {name for name, row in data["files"].items() if split in ("all", row["split"])}
                self.assertEqual({r["image"] for r in reports}, expected)
                self.assertTrue(all(r["engine"] == engine and r["split"] == split for r in reports))

    def test_protect_models_and_dataset(self):
        for argv in (["train.py", "training", "--engine", "rtdetr18", "--out", "models/rtdetr18/attempt"],
                     ["detect.py", "--batch", "--engine", "rtdetr18", "--dataset", "training"],
                     ["detect.py", "--batch", "--split", "val", "--dataset", "training"]):
            with patch("sys.argv", argv), self.assertRaises(SystemExit):
                (train if argv[0] == "train.py" else detect).main()
