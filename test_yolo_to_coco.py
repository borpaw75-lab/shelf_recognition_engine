import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from yolo_to_coco import convert


class TestYoloToCoco(unittest.TestCase):
    def test_converts_and_splits_deterministically(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "dataset"
            (root / "images").mkdir(parents=True)
            (root / "labels").mkdir()
            (root / "data.yaml").write_text("nc: 1\nnames: {0: product}\n")
            for index in range(10):
                name = f"photo{index}.jpg"
                Image.new("RGB", (100, 50), (index * 20, 0, 0)).save(root / "images" / name)
                annotation = ("0 0.3 0.4 0.7 0.4 0.7 0.6 0.3 0.6\n"
                              if index == 0 else "0 0.5 0.5 0.4 0.2\n")
                (root / "labels" / f"photo{index}.txt").write_text(annotation)
            output = Path(temporary) / "training_dataset"
            convert(root, output, seed=42)
            self.assertEqual([len(json.loads((output / f"{split}.json").read_text())["images"])
                              for split in ("train", "val", "test")], [8, 1, 1])
            data = json.loads((output / "train.json").read_text())
            self.assertEqual(data["categories"], [{"id": 1, "name": "product"}])
            self.assertEqual(data["annotations"][0]["bbox"], [30.0, 20.0, 40.0, 10.0])
            self.assertEqual(len(list((output / "images").iterdir())), 10)

    def test_refuses_multiple_classes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "dataset"
            (root / "images").mkdir(parents=True)
            (root / "labels").mkdir()
            (root / "data.yaml").write_text("nc: 2\nnames: [product, shelf]\n")
            with self.assertRaises(ValueError):
                convert(root, Path(temporary) / "out")


if __name__ == "__main__":
    unittest.main()
