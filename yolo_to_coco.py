"""Konwersja jedno-klasowego zbioru YOLO do COCO używanego przez projekt."""
import argparse
import ast
import hashlib
import json
import random
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from dataset import replace_directory

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")


def _names_from_yaml(path):
    """Odczytaj names z prostego data.yaml bez dokładania zależności PyYAML."""
    text = path.read_text(encoding="utf-8")
    match = re.search(r"(?m)^\s*names\s*:\s*(.*?)\s*$", text)
    if not match:
        nc = re.search(r"(?m)^\s*nc\s*:\s*(\d+)\s*$", text)
        count = int(nc.group(1)) if nc else 1
        return [str(i) for i in range(count)]
    value = match.group(1).strip()
    if value.startswith("{"):
        value = value[1:value.rfind("}")]
        pairs = re.findall(r"(?:^|,)\s*['\"]?(\d+)['\"]?\s*:\s*([^,]+)", value)
        return [name.strip().strip("'\"") for _, name in sorted(pairs, key=lambda pair: int(pair[0]))]
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError):
        parsed = [value.strip("'\"")]
    if isinstance(parsed, dict):
        return [str(parsed[key]) for key in sorted(parsed, key=lambda key: int(key))]
    if isinstance(parsed, (list, tuple)):
        return [str(name) for name in parsed]
    return [str(parsed)]


def _image_root(folder):
    return folder / "images" if (folder / "images").is_dir() else folder


def _label_for(image, image_root, label_root):
    relative = image.relative_to(image_root).with_suffix(".txt")
    direct = label_root / relative
    if direct.is_file():
        return direct
    matches = list(label_root.rglob(image.stem + ".txt"))
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ValueError(f"Brak pliku YOLO z adnotacjami dla {image}.")
    raise ValueError(f"Niejednoznaczny plik adnotacji dla {image}.")


def _read_boxes(label, width, height, image):
    boxes = []
    for line_number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if len(fields) == 5:
            try:
                class_id, cx, cy, box_width, box_height = map(float, fields)
            except ValueError as exc:
                raise ValueError(f"Niepoprawna adnotacja {label}:{line_number}.") from exc
        elif len(fields) >= 7 and len(fields[1:]) % 2 == 0:
            try:
                class_id = float(fields[0])
                points = list(map(float, fields[1:]))
            except ValueError as exc:
                raise ValueError(f"Niepoprawna adnotacja {label}:{line_number}.") from exc
            x_points, y_points = points[::2], points[1::2]
            cx = (min(x_points) + max(x_points)) / 2
            cy = (min(y_points) + max(y_points)) / 2
            box_width = max(x_points) - min(x_points)
            box_height = max(y_points) - min(y_points)
        else:
            raise ValueError(f"Niepoprawna adnotacja {label}:{line_number}.")
        if class_id != 0 or min(cx, cy, box_width, box_height) < 0 or max(cx, cy) > 1:
            raise ValueError(f"Współrzędne poza zakresem YOLO w {label}:{line_number}.")
        if box_width == 0 or box_height == 0:
            continue
        left = max(0.0, (cx - box_width / 2) * width)
        top = max(0.0, (cy - box_height / 2) * height)
        right = min(float(width), (cx + box_width / 2) * width)
        bottom = min(float(height), (cy + box_height / 2) * height)
        if right <= left or bottom <= top:
            raise ValueError(f"Ramka nie przecina obrazu w {label}:{line_number} ({image}).")
        box_width = right - left
        box_height = bottom - top
        boxes.append(dict(bbox=[left, top, box_width, box_height],
                          area=box_width * box_height, iscrowd=0,
                          category_id=1, source="yolo", verified=False))
    if not boxes:
        raise ValueError(f"Pusty plik adnotacji dla {image}: {label}.")
    return boxes


def _coco(split, records, annotations, source_name):
    images = [record for record in records if record["split"] == split]
    ids = {record["id"] for record in images}
    return dict(info=dict(source="yolo", source_name=source_name, split=split, verified=False),
                images=[{key: value for key, value in record.items() if key != "split"} for record in images],
                annotations=[ann for ann in annotations if ann["image_id"] in ids],
                categories=[dict(id=1, name="product")])


def _split_photos(photos, seed):
    groups = {}
    for photo in photos:
        with photo.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        groups.setdefault(digest, []).append(photo)
    target = {"train": max(1, round(len(photos) * .8)),
              "val": max(1, round(len(photos) * .1))}
    target["test"] = len(photos) - target["train"] - target["val"]
    while target["test"] < 1:
        target["train"] -= 1
        target["test"] += 1
    keys = list(groups)
    random.Random(seed).shuffle(keys)
    keys.sort(key=lambda key: len(groups[key]), reverse=True)
    assigned = {split: [] for split in SPLITS}
    counts = {split: 0 for split in SPLITS}
    for key in keys:
        split = max(SPLITS, key=lambda name: target[name] - counts[name])
        assigned[split].extend(groups[key])
        counts[split] += len(groups[key])
    return [(photo, split) for split in SPLITS for photo in assigned[split]], counts


def convert(source, output=Path("training_dataset"), seed=42, refresh=False):
    source = Path(source)
    output = Path(output)
    if source.is_symlink() or not source.is_dir():
        raise ValueError(f"Oczekiwano katalogu YOLO: {source}")
    if output.exists() and not refresh:
        raise ValueError(f"Katalog {output} już istnieje. Dodaj --refresh, aby go zastąpić.")
    yaml_path = source / "data.yaml"
    if not yaml_path.is_file():
        raise ValueError(f"Brak {yaml_path}.")
    names = _names_from_yaml(yaml_path)
    if len(names) != 1:
        raise ValueError(f"Zbiór ma {len(names)} klas. Ten projekt oczekuje jednej klasy product.")
    image_root = _image_root(source)
    label_root = source / "labels"
    if not label_root.is_dir():
        raise ValueError(f"Brak katalogu adnotacji {label_root}.")
    photos = sorted((path for path in image_root.rglob("*")
                     if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
                    key=lambda path: path.relative_to(image_root).as_posix())
    if len(photos) < 3:
        raise ValueError("Do podziału 80/10/10 potrzebne są co najmniej 3 zdjęcia.")
    photos, counts = _split_photos(photos, seed)
    with TemporaryDirectory(dir=output.parent if output.parent.exists() else None) as temporary:
        stage = Path(temporary) / output.name
        images_dir = stage / "images"
        images_dir.mkdir(parents=True)
        records, annotations = [], []
        for image_id, (photo, split) in enumerate(photos, 1):
            with Image.open(photo) as image:
                width, height = image.size
            destination = images_dir / f"{image_id:06d}{photo.suffix.lower()}"
            shutil.copyfile(photo, destination)
            label = _label_for(photo, image_root, label_root)
            boxes = _read_boxes(label, width, height, photo)
            record = dict(id=image_id, file_name=f"images/{destination.name}",
                          original_name=photo.name, source_name=photo.name,
                          width=width, height=height, split=split)
            records.append(record)
            for box in boxes:
                annotations.append(dict(box, id=len(annotations) + 1, image_id=image_id))
        for split in SPLITS:
            (stage / f"{split}.json").write_text(
                json.dumps(_coco(split, records, annotations, str(source)),
                           ensure_ascii=False, indent=2), encoding="utf-8")
        stage_info = dict(source=str(source), seed=seed, images=len(records),
                          splits=counts,
                          class_name=names[0])
        (stage / "conversion.json").write_text(
            json.dumps(stage_info, ensure_ascii=False, indent=2), encoding="utf-8")
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            replace_directory(stage, output)
        else:
            stage.rename(output)
    print(f"Skonwertowano {len(photos)} zdjęć do {output} · train={counts['train']} val={counts['val']} test={counts['test']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="bash run.sh --yolo-to-coco")
    parser.add_argument("source", nargs="?", type=Path, default=Path("dataset"), help="Katalog YOLO, domyślnie dataset/")
    parser.add_argument("--out", type=Path, default=Path("training_dataset"), help="Katalog COCO, domyślnie training_dataset/")
    parser.add_argument("--seed", type=int, default=42, help="Ziarno losowego podziału, domyślnie 42")
    parser.add_argument("--refresh", action="store_true", help="Zastąp istniejący katalog wynikowy")
    args = parser.parse_args()
    try:
        convert(args.source, args.out, args.seed, args.refresh)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
