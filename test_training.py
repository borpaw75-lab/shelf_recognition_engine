import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import detect
import train


class TestTraining(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.photos = self.root / "input"
        self.photos.mkdir()
        self.dataset = self.root / "dataset"
        self.out = self.root / "results"
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (100, 60), "white").save(self.photos / "a.jpg", exif=exif)

    def export(self, rows, *, previews=True, refresh=False):
        argv = ["detect.py", "--batch", str(self.photos), "--dataset", str(self.dataset)]
        if previews:
            argv.extend(["--out", str(self.out)])
        if refresh:
            argv.append("--refresh")
        with patch("shelfset.shelf_predictor") as predictor, patch("sys.argv", argv), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            predictor.return_value.__enter__.return_value.return_value.tolist.return_value = rows
            return detect.main()

    def test_refresh_creates_manifest_in_empty_directory(self):
        self.dataset.mkdir()
        self.assertEqual(self.export([[.3, .2, .7, .9, .88, 0]], previews=False, refresh=True), 0)
        self.assertEqual(len(train.samples(self.dataset)), 1)

    def test_refresh_without_manifest_preserves_references(self):
        (self.dataset / "images").mkdir(parents=True)
        (self.dataset / ".DS_Store").touch()
        (self.dataset / "images/.DS_Store").touch()
        (self.dataset / "reference.json").write_text('{"test.jpg": []}')
        (self.dataset / "reference.jpg").write_bytes(b"preview")
        Image.new("RGB", (100, 100)).save(self.photos / "test.jpg")
        self.assertEqual(self.export([[.3, .2, .7, .9, .88, 0]], previews=False, refresh=True), 0)
        self.assertEqual(len(train.samples(self.dataset)), 1)
        self.assertEqual((self.dataset / "reference.json").read_text(), '{"test.jpg": []}')
        self.assertEqual((self.dataset / "reference.jpg").read_bytes(), b"preview")

    def test_refresh_without_manifest_protects_existing_images(self):
        image = self.dataset / "images/000001.png"
        image.parent.mkdir(parents=True)
        image.write_bytes(b"original")
        with self.assertRaises(SystemExit):
            self.export([[.3, .2, .7, .9, .88, 0]], previews=False, refresh=True)
        self.assertEqual(image.read_bytes(), b"original")
        self.assertFalse((self.dataset / "train.json").exists())

    def test_dataset_only_and_refresh(self):
        from contextlib import chdir
        rows = [[.3, .2, .7, .9, .88, 0]]
        with chdir(self.root):
            self.dataset = self.root / "training"
            self.assertEqual(self.export(rows, previews=False, refresh=True), 0)
            ref = self.dataset / "reference.json"
            ref.write_text('{"test.jpg": []}')
            (self.dataset / "reference.jpg").write_bytes(b"preview")
            for name in ("test.jpg", "new.jpg"):
                Image.new("RGB", (100, 100)).save(self.photos / name)
            self.assertEqual(self.export(rows, previews=False, refresh=True), 0)
            data = json.loads((self.dataset / "train.json").read_text())
            self.assertEqual([x["original_name"] for x in data["images"]], ["a.jpg", "new.jpg"])
            self.assertEqual(json.loads(ref.read_text()), {"test.jpg": []})
            self.assertEqual((self.dataset / "reference.jpg").read_bytes(), b"preview")
            self.assertFalse(self.out.exists())

    def test_export_uses_project_reference_for_another_target(self):
        from contextlib import chdir
        rows = [[.3, .2, .7, .9, .88, 0]]
        with chdir(self.root):
            reference = Path("training/reference.json")
            reference.parent.mkdir()
            reference.write_text('{"test.jpg": []}')
            Image.new("RGB", (100, 100)).save(self.photos / "test.jpg")
            self.assertEqual(self.export(rows, previews=False), 0)
            data = json.loads((self.dataset / "train.json").read_text())
            self.assertEqual([x["original_name"] for x in data["images"]], ["a.jpg"])
            self.assertFalse(self.out.exists())

    def test_refresh_rejects_unrelated_files(self):
        rows = [[.3, .2, .7, .9, .88, 0]]
        self.assertEqual(self.export(rows, previews=False), 0)
        notes = self.dataset / "notes.txt"
        notes.write_text("zachowaj")
        with self.assertRaises(SystemExit):
            self.export(rows, previews=False, refresh=True)
        self.assertEqual(notes.read_text(), "zachowaj")

    def test_refresh_preserves_old_data_on_error(self):
        rows = [[.3, .2, .7, .9, .88, 0]]
        self.assertEqual(self.export(rows, previews=False), 0)
        manifest = self.dataset / "train.json"
        original = manifest.read_bytes()
        (self.photos / "bad.jpg").write_bytes(b"invalid")
        self.assertEqual(self.export(rows, previews=False, refresh=True), 1)
        self.assertEqual(manifest.read_bytes(), original)
        data = json.loads(original)
        data["annotations"][0]["verified"] = True
        manifest.write_text(json.dumps(data))
        with self.assertRaises(SystemExit):
            self.export(rows, previews=False, refresh=True)
        self.assertEqual(json.loads(manifest.read_text()), data)

    def test_roundtrip(self):
        self.assertEqual(self.export([[.3, .2, .7, .9, .88, 0]]), 0)
        data = json.loads((self.dataset / "train.json").read_text())
        ann, = data["annotations"]
        self.assertEqual(ann["bbox"], [10, 20, 40, 70])
        self.assertEqual(ann["area"], 2800)
        self.assertEqual(ann["score"], .88)
        self.assertEqual(ann["category_id"], 1)
        self.assertFalse(ann["verified"])
        self.assertEqual(ann["source"], "shelfset")
        (path, target), = train.samples(self.dataset)
        self.assertEqual(target["annotations"][0]["category_id"], 0)
        with Image.open(path) as im:
            self.assertEqual(im.size, (60, 100))
            self.assertEqual(im.getpixel((10, 20)), (255, 255, 255))
        self.assertTrue((self.out / "a.jpg_boxes.json").is_file())
        with self.assertRaises(SystemExit):
            self.export([])
        ann["bbox"][2] = 90
        (self.dataset / "train.json").write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            train.samples(self.dataset)

    def test_incomplete_dataset_not_published(self):
        (self.photos / "b.png").write_bytes(b"invalid")
        self.assertEqual(self.export([[.3, .2, .7, .9, .88, 0]]), 1)
        self.assertFalse(self.dataset.exists())

    def test_no_detections(self):
        with self.assertRaises(SystemExit):
            self.export([])
        self.assertFalse(self.dataset.exists())

    def test_protect_model(self):
        argv = ["train.py", str(self.dataset), "--out", str(self.out)]
        self.out.mkdir()
        with patch("sys.argv", argv), patch("train.train") as run, \
                redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            train.main()
        run.assert_not_called()

    @patch("train.train")
    def test_training_defaults(self, run):
        argv = ["train.py", str(self.dataset), "--out", str(self.out)]
        with patch("sys.argv", argv):
            train.main()
        args = run.call_args.args[0]
        self.assertEqual(args.device, "auto")
        self.assertTrue(args.promote)
        self.assertEqual((args.model, args.size, args.init_label), (detect.DEFAULT, 896, "bottle"))
        self.assertEqual((args.lr, args.epochs, args.patience), (1e-5, 5, 2))
        with patch("sys.argv", argv + ["--model", "models/other", "--no-promote"]):
            train.main()
        self.assertIsNone(run.call_args.args[0].size)
        self.assertFalse(run.call_args.args[0].promote)

    def test_temporary_training_and_backup_rotation(self):
        main = self.root / "models/rtdetr18"
        main.mkdir(parents=True)
        backups = main.parent / "backups"

        def save(folder, value):
            folder.mkdir(exist_ok=True)
            for name in ("config.json", "model.safetensors", "preprocessor_config.json", "training.json"):
                (folder / name).write_text(value)

        def candidate(args):
            self.assertTrue(args.temporary and args.promote)
            self.assertEqual(args.device, "auto")
            self.assertTrue(args.offline)
            save(args.out, "candidate")
            train.promote_best(args.out, "cpu", [object()])

        save(main, "original")
        argv = ["train.py", str(self.dataset), "--offline", "--device", "auto"]
        with patch("sys.argv", argv), patch("train.PRODUCT_MODEL", main), \
                patch("train.saved_score", side_effect=[.8, .7, .7, .8, .9, .8]), \
                patch("train.train", side_effect=candidate) as run, redirect_stdout(io.StringIO()):
            train.main()
            self.assertFalse(run.call_args.args[0].out.parent.exists())
            first, = backups.iterdir()
            self.assertEqual((first / "model.safetensors").read_text(), "original")
            self.assertEqual((main / "model.safetensors").read_text(), "candidate")
            train.main()
            self.assertFalse(run.call_args.args[0].out.parent.exists())
            self.assertEqual(list(backups.iterdir()), [first])
            train.main()
            self.assertFalse(first.exists())
            latest, = backups.iterdir()
            self.assertEqual((latest / "model.safetensors").read_text(), "candidate")
            self.assertFalse(run.call_args.args[0].out.parent.exists())

    def test_temporary_training_error_and_no_promote(self):
        main = self.root / "models/rtdetr18"
        argv = ["train.py", str(self.dataset)]
        with patch("train.PRODUCT_MODEL", main), patch("train.train", side_effect=RuntimeError("test")) as run, \
                redirect_stderr(io.StringIO()):
            with patch("sys.argv", argv + ["--no-promote"]), self.assertRaises(SystemExit):
                train.main()
            run.assert_not_called()
            with patch("sys.argv", argv), self.assertRaises(SystemExit):
                train.main()
            self.assertFalse(run.call_args.args[0].out.parent.exists())
            self.assertFalse(main.exists())

    def test_prune_preserves_unrelated_data(self):
        keep = self.root / "rtdetr18_20261225_120000_000000"
        keep.mkdir()
        custom = self.root / "rtdetr18_20261224_130000_000000"
        custom.mkdir()
        (custom / "notes.txt").write_text("ważne")
        with redirect_stdout(io.StringIO()):
            train.prune_backups(keep)
        self.assertTrue(keep.exists())
        self.assertEqual((custom / "notes.txt").read_text(), "ważne")
        with self.subTest(symlink="backup"):
            link = self.root / "rtdetr18_20261223_110000_000000"
            try:
                link.symlink_to(custom, target_is_directory=True)
            except OSError as exc:
                if getattr(exc, "winerror", None) == 1314:
                    self.skipTest("Windows nie zezwala na tworzenie dowiązań symbolicznych.")
                raise
            with redirect_stdout(io.StringIO()):
                train.prune_backups(keep)
            self.assertTrue(link.is_symlink())

    @patch("detect.process_batch", return_value=0)
    def test_local_rtdetr18_model(self, run):
        argv = ["detect.py", "--batch", "--engine", "rtdetr18"]
        with patch("detect.PRODUCT_MODEL", self.root), patch("sys.argv", argv):
            detect.main()
        args = run.call_args.args[0]
        self.assertEqual(args.device, "auto")
        self.assertEqual(args.model, str(self.root))
        self.assertEqual((args.threshold, args.tile, args.nms, args.roi), (.15, 0, False, None))
        with patch("sys.argv", argv + ["--model", "custom"]):
            detect.main()
        self.assertEqual(run.call_args.args[0].model, "custom")
        self.assertEqual(run.call_args.args[0].threshold, .15)
        with patch("sys.argv", argv + ["--model", "custom", "--threshold", "0.35"]):
            detect.main()
        self.assertEqual(run.call_args.args[0].threshold, .35)
        with patch("sys.argv", argv + ["--model", detect.DEFAULT]), redirect_stdout(io.StringIO()):
            detect.main()
        self.assertEqual(run.call_args.args[0].threshold, .35)

    @patch("detect.detect_products", return_value=[])
    def test_validation_threshold(self, predict):
        from unittest.mock import Mock
        items = [(self.photos / "a.jpg", {"annotations": [{"bbox": [1, 2, 3, 4]}]})]
        train.validate(Mock(), Mock(), items)
        self.assertEqual(predict.call_args.args[1].threshold, .15)

    @patch("torch.cuda.is_available")
    @patch("torch.backends.mps.is_available")
    def test_device_selection(self, mps_available, cuda_available):
        mps_available.return_value = True
        cuda_available.return_value = True
        self.assertEqual(detect.select_device("cpu"), "cpu")
        mps_available.assert_not_called()
        cuda_available.assert_not_called()
        self.assertEqual(detect.select_device("auto"), "cuda")
        self.assertEqual(detect.select_device("cuda"), "cuda")
        self.assertEqual(detect.select_device("mps"), "mps")
        cuda_available.return_value = False
        self.assertEqual(detect.select_device("auto"), "mps")
        with self.assertRaisesRegex(ValueError, "CUDA"):
            detect.select_device("cuda")
        mps_available.return_value = False
        self.assertEqual(detect.select_device("auto"), "cpu")
        with self.assertRaisesRegex(ValueError, "MPS"):
            detect.select_device("mps")

    def test_shelfset_rejects_gpu(self):
        for device in ("mps", "cuda"):
            with self.subTest(device=device), patch("sys.argv", ["detect.py", "--batch", "--device", device]), \
                    redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as exc:
                detect.main()
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("ShelfSet używa TensorFlow Lite na CPU", stderr.getvalue())

    def test_random_validation_and_explicit_prefix(self):
        names = ["Sklep_B_2026-12-22_01.jpg", "Sklep_B_2026-12-22_02.jpg",
                 "Sklep_C_2026-12-21_03.jpg"]
        for i, name in enumerate(names):
            Image.new("RGB", (100, 100), (i * 80, 0, 0)).save(self.photos / name)
        self.assertEqual(self.export([[.3, .2, .7, .9, .88, 0]]), 0)
        tr, val, prefix = train.split_samples(self.dataset)
        self.assertEqual((len(tr), len(val), prefix), (3, 1, None))
        tr, val, prefix = train.split_samples(self.dataset, "Sklep_B_")
        self.assertEqual((len(tr), len(val)), (2, 2))
        self.assertTrue(set(p for p, _ in tr).isdisjoint(p for p, _ in val))
        with self.assertRaises(ValueError):
            train.split_samples(self.dataset, "Sklep_X")

    def test_validation_independent_of_filenames_and_order(self):
        for i in range(9):
            Image.new("RGB", (100, 100), (i * 20, 0, 0)).save(self.photos / f"img{i:05}.png")
        self.assertEqual(self.export([[.3, .2, .7, .9, .88, 0]]), 0)
        tr, val, _ = train.split_samples(self.dataset)
        self.assertEqual((len(tr), len(val)), (8, 2))
        manifest = self.dataset / "train.json"
        data = json.loads(manifest.read_text())
        data["images"].reverse()
        for i, entry in enumerate(data["images"]):
            entry["original_name"] = f"Sklep_A_2026-12-25_{i}.jpg"
        manifest.write_text(json.dumps(data))
        tr2, val2, _ = train.split_samples(self.dataset)
        self.assertCountEqual(tr, tr2)
        self.assertCountEqual(val, val2)

    def test_identical_copies_stay_together(self):
        for name in ("b.jpg", "c.jpg"):
            Image.new("RGB", (100, 100), "red").save(self.photos / name)
        self.assertEqual(self.export([[.3, .2, .7, .9, .88, 0]]), 0)
        tr, val, _ = train.split_samples(self.dataset)
        self.assertTrue(tr and val)
        self.assertTrue({p.read_bytes() for p, _ in tr}.isdisjoint(p.read_bytes() for p, _ in val))

    def test_duplicate_is_only_one_hit(self):
        pred = dict(score=.8, xyxy=[3, 5, 23, 45])
        ann = dict(bbox=[3, 5, 20, 40])
        self.assertEqual(train.count_matches([pred, pred], [ann]), 1)
        self.assertEqual(train.count_matches([], [ann]), 0)

    def test_product_transfer(self):
        import torch
        from types import SimpleNamespace
        from torch import nn
        cfg = SimpleNamespace(id2label={0: "cat", 1: "bottle"}, label2id={"cat": 0, "bottle": 1},
                              num_denoising=100, num_labels=2)
        net = SimpleNamespace(enc_score_head=nn.Linear(8, 2), denoising_class_embed=nn.Embedding(3, 8))
        heads = nn.ModuleList([nn.Linear(8, 2) for _ in range(6)])
        model = SimpleNamespace(config=cfg, model=net, class_embed=heads)
        expected = [(h.weight[1].clone(), h.bias[1].clone()) for h in [net.enc_score_head, *heads]]
        embeddings = net.denoising_class_embed.weight.detach().clone()
        self.assertEqual(train.init_product(model, "bottle"), "bottle")
        for (weight, bias), head in zip(expected, [net.enc_score_head, *heads]):
            self.assertTrue(torch.equal(head.weight[0], weight))
            self.assertTrue(torch.equal(head.bias[0], bias))
            self.assertEqual(head.out_features, 1)
        self.assertTrue(torch.equal(net.denoising_class_embed.weight, embeddings[[1, 2]]))
        self.assertEqual(net.denoising_class_embed.padding_idx, 1)
        self.assertEqual(cfg.id2label, {0: "product"})
        previous = heads[0]
        self.assertEqual(train.init_product(model, "bottle"), "product")
        self.assertIs(heads[0], previous)

    def test_early_stop_keeps_best_weights(self):
        import torch
        from types import SimpleNamespace
        from unittest.mock import Mock
        from torch import nn

        class TinyDetector(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = nn.Module()
                self.model.backbone = nn.Identity()
                self.value = nn.Parameter(torch.tensor(1.0))
                self.config = SimpleNamespace(id2label={0: "product"})

            def forward(self):
                return SimpleNamespace(loss=self.value.square())

            def save_pretrained(self, folder, **kwargs):
                (Path(folder) / "weight").write_text(str(self.value.item()))

        model = TinyDetector()
        processor = Mock(return_value={})
        self.assertEqual(self.export([[.3, .2, .7, .9, .88, 0]]), 0)
        items = train.samples(self.dataset)
        args = SimpleNamespace(model="test", device="cpu", out=self.out / "tiny", dataset=self.dataset, lr=.01,
                               size=896, val_prefix="X", init_label="bottle", epochs=8, patience=2)
        scores = [dict(f1=s) for s in [.2, .5, .7, .7, .6]]
        with patch("detect.load_detector", return_value=(processor, model)), \
                patch("train.split_samples", return_value=(items, items, "X")), \
                patch("train.validate", side_effect=scores), redirect_stdout(io.StringIO()) as log:
            train.train(args)
        self.assertIn("[BEZ ZMIAN] Opcja --no-promote", log.getvalue())
        report = json.loads((args.out / "training.json").read_text())
        self.assertEqual(report["device"], "cpu")
        self.assertEqual(report["val_threshold"], .15)
        self.assertEqual((report["best_epoch"], report["epochs"]), (2, 4))
        self.assertTrue(report["early_stopped"])
        self.assertEqual(report["best_f1"], .7)
        self.assertGreater(float((args.out / "weight").read_text()), model.value.item())
        self.assertEqual(processor.size, dict(width=896, height=896))

    def test_promotion_and_backup(self):
        main = self.root / "models/rtdetr18"
        main.mkdir(parents=True)
        self.out.mkdir()
        (main / "weights").write_text("old")
        (self.out / "weights").write_text("new")
        val = [object()]
        with patch("train.PRODUCT_MODEL", main), patch("train.saved_score") as score, \
                redirect_stdout(io.StringIO()) as log:
            self.assertFalse(train.promote_best(self.out, "cpu", []))
            self.assertIn("[BEZ ZMIAN] Brak walidacji", log.getvalue())
            score.assert_not_called()
            for scores, reason in [((.5, .6), "Nowy model jest gorszy"), ((.6, .6), "Remis")]:
                score.side_effect = scores
                self.assertFalse(train.promote_best(self.out, "cpu", val))
                self.assertIn(f"[BEZ ZMIAN] {reason}", log.getvalue().splitlines()[-1])
                self.assertEqual((main / "weights").read_text(), "old")
            self.assertFalse((main.parent / "backups").exists())
            score.side_effect = [.7, .6]
            self.assertTrue(train.promote_best(self.out, "cpu", val))
            self.assertIn("dotychczasowy 60,00% | nowy 70,00% | zmiana +10,00 p.p.", log.getvalue())
            self.assertIn("[NADPISANO] Nowy model jest lepszy", log.getvalue().splitlines()[-1])
            self.assertEqual((main / "weights").read_text(), "new")
            self.assertEqual((self.out / "weights").read_text(), "new")
            backup, = (main.parent / "backups").iterdir()
            self.assertEqual((backup / "weights").read_text(), "old")

    def test_first_model_notification(self):
        self.out.mkdir()
        with patch("train.PRODUCT_MODEL", self.root / "main"), patch("train.saved_score", return_value=.7), \
                redirect_stdout(io.StringIO()) as log:
            self.assertTrue(train.promote_best(self.out, "cpu", [object()]))
        self.assertIn("[UTWORZONO]", log.getvalue())
        self.assertNotIn("[NADPISANO]", log.getvalue())

    def test_promotion_rollback(self):
        main = self.root / "models/rtdetr18"
        main.mkdir(parents=True)
        (main / "weights").write_text("old")
        self.out.mkdir()
        rename = Path.rename

        def fail_install(src, dst):
            if src.name == "model" and dst == main:
                raise OSError("test")
            return rename(src, dst)

        with patch("train.PRODUCT_MODEL", main), patch("train.saved_score", side_effect=[.8, .7]), \
                patch.object(Path, "rename", fail_install), redirect_stdout(io.StringIO()) as log:
            with self.assertRaises(OSError):
                train.promote_best(self.out, "cpu", [object()])
        self.assertIn("Przywrócono poprzedni model", log.getvalue())
        self.assertNotIn("[NADPISANO]", log.getvalue())
        self.assertEqual((main / "weights").read_text(), "old")
