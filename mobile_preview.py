"""Pokaż detekcje z eksportu ONNX na trzech losowych zdjęciach testowych."""

import argparse
import json
import random
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from detect import PRODUCT_THRESHOLD, project, save


def preview(args):
    import onnxruntime as ort
    import torch
    from PIL import Image, ImageOps
    from transformers import RTDetrImageProcessor

    model = args.model
    if model is None:
        exports = Path("mobile/android/rtdetr18")
        latest = json.loads((exports / "latest.json").read_text(encoding="utf-8"))
        model = exports / latest["version"]

    split = json.loads((args.dataset / "test.json").read_text(encoding="utf-8"))
    photos = sorted({args.dataset / record["file_name"] for record in split["images"]})
    if len(photos) < 3:
        raise ValueError("Podgląd wymaga co najmniej trzech różnych zdjęć w test.json.")
    photos = random.Random(args.seed).sample(photos, 3)

    processor = RTDetrImageProcessor.from_pretrained(model, local_files_only=True)
    labels = json.loads((model / "labels.json").read_text(encoding="utf-8"))
    session = ort.InferenceSession(str(model / "model.onnx"), providers=["CPUExecutionProvider"])
    input_names = [info.name for info in session.get_inputs()]
    out = args.out or Path("results") / datetime.now().strftime("mobile_preview_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)

    for path in photos:
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        inputs = processor(images=image, return_tensors="np")
        logits, boxes = session.run(["logits", "pred_boxes"], {name: inputs[name] for name in input_names})
        predictions = processor.post_process_object_detection(
            SimpleNamespace(logits=torch.from_numpy(logits), pred_boxes=torch.from_numpy(boxes)),
            threshold=args.threshold,
            target_sizes=[(image.height, image.width)],
        )[0]
        detections = []
        for box, score, label in zip(predictions["boxes"].tolist(), predictions["scores"].tolist(),
                                     predictions["labels"].tolist()):
            coords = project(box, (0, 0, *image.size))
            if coords:
                detections.append(dict(label=labels[str(label)], score=round(score, 5), xyxy=coords))
        save(image, detections, SimpleNamespace(image=path, model=str(model), engine="rtdetr18",
                                               device="cpu", split="test", threshold=args.threshold,
                                               tile=0, batch=True, out=out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Katalog paczki ONNX, domyślnie najnowszy eksport Androida")
    parser.add_argument("--dataset", type=Path, default=Path("training"), help="Katalog zbioru z test.json")
    parser.add_argument("--out", type=Path, help="Nowy katalog wynikowy, domyślnie w results/")
    parser.add_argument("--seed", type=int, help="Ziarno pozwalające powtórzyć losowanie")
    parser.add_argument("--threshold", type=float, default=PRODUCT_THRESHOLD, help="Próg detekcji")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("Próg musi mieścić się w przedziale od 0 do 1.")
    try:
        preview(args)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
