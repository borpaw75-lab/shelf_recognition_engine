"""Lokalna detekcja RT-DETR i ShelfSet. Współrzędne w pikselach po korekcie EXIF."""
import argparse
import json
import math
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare_source import PHOTO_EXTENSIONS, source_records

DEFAULT = "PekingU/rtdetr_r18vd"
BASE_MODELS = {"rtdetr18": DEFAULT}
PRODUCT_MODEL = Path(__file__).resolve().parent / "models" / "rtdetr18"
PRODUCT_THRESHOLD = 0.15


def product_folder(engine, model_root):
    if engine != "rtdetr18":
        raise ValueError(f"Nieznany silnik {engine}. Dostępny jest tylko rtdetr18.")
    return model_root


def has_model(folder):
    # Puste katalogi czekają na pierwszy trening. Nie ignoruj uszkodzonego modelu.
    return folder.is_dir() and any(p.name != ".DS_Store" for p in folder.iterdir())


def check_architecture(engine, config):
    depths = {"rtdetr18": [2, 2, 2, 2]}
    if (engine not in depths or config.model_type != "rt_detr"
            or list(config.backbone_config.depths) != depths[engine]):
        raise ValueError(f"Wagi nie pasują do silnika {engine}. Sprawdź --engine i --model.")


def starts(length, size):
    if length <= size:
        return [0]
    steps = math.ceil((length - size) / (size * .8))
    return [round(i * (length - size) / steps) for i in range(steps + 1)]


def regions(width, height, size):
    if not size:
        yield (0, 0, width, height)
        return
    for y in starts(height, size):
        for x in starts(width, size):
            yield x, y, min(width, x + size), min(height, y + size)


def project(box, region):
    x, y, right, bottom = region
    a, b, c, d = box
    out = [max(x, round(x+a)), max(y, round(y+b)),
           min(right, round(x+c)), min(bottom, round(y+d))]
    if out[2] > out[0] and out[3] > out[1]:
        return out


def iou(a, b):
    def area(r):
        return max(0, r[2]-r[0]) * max(0, r[3]-r[1])
    inter = area([max(a[0], b[0]), max(a[1], b[1]),
                  min(a[2], b[2]), min(a[3], b[3])])
    return inter / (area(a) + area(b) - inter)


def merge(detections):
    kept = []
    for item in sorted(detections, key=lambda x: -x["score"]):
        if not any(k["label"] == item["label"] and
                   iou(k["xyxy"], item["xyxy"]) > .55 for k in kept):
            kept.append(item)
    return kept


def filter_detections(found, roi, nms):
    if roi:
        left, top, right, bottom = roi
        def inside(item):
            x, y, r, b = item["xyxy"]
            return left <= (x+r)/2 < right and top <= (y+b)/2 < bottom
        found = [item for item in found if inside(item)]
    return merge(found) if nms else found


def add_device_option(parser):
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto",
                        help="RT-DETR: auto wybiera pierwsze dostępne urządzenie z listy CUDA, MPS, CPU")


def select_device(requested):
    import torch
    if requested == "cpu":
        return "cpu"
    if requested in ("auto", "cuda") and torch.cuda.is_available():
        return "cuda"
    if requested == "cuda":
        raise ValueError("CUDA jest niedostępna. Sprawdź sterownik NVIDIA i wersję PyTorch z CUDA.")
    if requested in ("auto", "mps") and torch.backends.mps.is_available():
        return "mps"
    if requested == "mps":
        raise ValueError("MPS jest niedostępne w tym środowisku. Użyj --device cpu lub auto.")
    return "cpu"


def load_detector(args, *, for_training=False):
    # Trening przenosi model dopiero po utworzeniu nowych klasyfikatorów.
    device = "cpu" if for_training else select_device(getattr(args, "device", "auto"))
    from transformers import AutoConfig, RTDetrForObjectDetection, RTDetrImageProcessor

    engine = getattr(args, "engine", "rtdetr18")
    config = AutoConfig.from_pretrained(args.model, local_files_only=args.offline)
    check_architecture(engine, config)
    processor = RTDetrImageProcessor.from_pretrained(args.model, local_files_only=args.offline)
    model = RTDetrForObjectDetection.from_pretrained(
        args.model, config=config, local_files_only=args.offline, use_safetensors=True
    ).to(device).eval()
    if not for_training:
        args.device = device
        print(f"{engine} · urządzenie {device}", flush=True)
    return processor, model


def detect_products(image, args, components=None):
    import torch
    from shelfset import truncated
    skip_cut = getattr(args, "skip_cut", False)
    processor, model = components if components is not None else load_detector(args)
    device = next(model.parameters()).device
    found = []
    with torch.inference_mode():
        for region in regions(*image.size, args.tile):
            crop = image.crop(region)
            inputs = processor(images=crop, return_tensors="pt").to(device)
            pred = processor.post_process_object_detection(
                model(**inputs), threshold=args.threshold,
                target_sizes=torch.tensor([[crop.height, crop.width]], device=device)
            )[0]
            # Jeden transfer na tensor zamiast synchronizacji GPU dla każdej ramki.
            for box, score, label in zip(pred["boxes"].tolist(), pred["scores"].tolist(),
                                         pred["labels"].tolist()):
                coords = project(box, region)
                if coords and not (skip_cut and truncated(coords, region, image.size)):
                    found.append(dict(label=model.config.id2label[label],
                                      score=round(score, 5), xyxy=coords))
    return found


def save(image, detections, args):
    from PIL import ImageDraw, ImageFont
    args.out.mkdir(parents=True, exist_ok=True)
    # W partii regał.jpg i regał.png muszą mieć osobne wyniki.
    base = args.image.name if getattr(args, "batch", False) else args.image.stem
    jpg = args.out / (base + "_boxes.jpg")
    data = args.out / (base + "_boxes.json")
    if args.image.resolve() in (jpg.resolve(), data.resolve()):
        raise ValueError("Wybierz inny katalog wynikowy.")
    report = dict(image=args.image.name, width=image.width, height=image.height,
                  engine=getattr(args,"engine","rtdetr18"), model=Path(args.model).name if Path(args.model).is_file() else args.model, threshold=args.threshold, tile=args.tile,
                  count=len(detections), detections=detections)
    if report["engine"] in BASE_MODELS and hasattr(args, "device"):
        report["device"] = args.device
    if getattr(args, "split", None):
        report["split"] = args.split
    if getattr(args, "roi", None):
        report["roi"] = args.roi
    if getattr(args, "nms", False):
        report["nms_iou"] = .55
    if getattr(args, "skip_cut", False):
        report["skip_cut"] = True
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    scale = max(1, round(max(image.size)/1400))
    font = ImageFont.load_default(size=14*scale)
    for det in detections:
        x, y, r, b = det["xyxy"]
        draw.rectangle((x,y,r-1,b-1), outline="#00ff60", width=2*scale)
        text = f'{det["label"]} {det["score"]:.0%}'
        left, top, right, bottom = draw.textbbox((0,0), text, font=font)
        w, h = right-left+6, bottom-top+6
        xx, yy = max(0,min(x,image.width-w)), max(0,min(y,image.height-h))
        draw.rectangle((xx,yy,xx+w,yy+h), fill="#06472c")
        draw.text((xx+3-left,yy+3-top),text,font=font,fill="white")
    canvas.save(jpg, quality=95)
    data.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wykryte obiekty: {len(detections)}\n{jpg.resolve()}\n{data.resolve()}")


def process_image(args, detector=None, dataset=None):
    from PIL import Image, ImageOps
    with Image.open(args.image) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    if args.roi and (args.roi[2] > image.width or args.roi[3] > image.height):
        raise ValueError(f"--roi poza zdjęciem {image.width} × {image.height} px.")
    if args.engine == "shelfset":
        from shelfset import detect_shelf
        found = detect_shelf(image, args, regions, project, detector)
    else:
        found = detect_products(image, args, detector)
    detections = filter_detections(found, args.roi, args.tile or args.nms)
    if args.out is not None:
        save(image, detections, args)
    if dataset is not None:
        dataset.add(args.image, image, detections, args.original_name)


def process_batch(args, dataset=None, excluded=()):
    from PIL import Image
    folder = args.image
    if folder == Path("source") and not folder.exists():
        raise ValueError("Brak source/. Najpierw uruchom bash run.sh --prepare-source.")
    folder.mkdir(parents=True, exist_ok=True)
    subset = args.split if args.split != "all" else None
    records = source_records(folder) if dataset is not None or subset else {}
    if subset and not any(row.get("split") == subset for row in records.values()):
        raise ValueError(f"Brak podziału {subset} w {folder}/.source.json.")
    originals = {name: row["original_name"] for name, row in records.items()}
    if dataset is not None:
        dataset.splits = {name: row["split"] for name, row in records.items() if "split" in row}
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        if folder.samefile(args.out):
            raise ValueError("Wybierz osobny katalog wynikowy przez --out.")
    photos = []
    for path in sorted(folder.iterdir()):
        if path.name.startswith(".") or not path.is_file():
            continue
        if subset and records.get(path.name, {}).get("split") != subset:
            continue
        if path.name in excluded or originals.get(path.name) in excluded:
            print(f"Pomijam zdjęcie testowe: {path.name}")
        elif path.suffix.lower() in PHOTO_EXTENSIONS:
            photos.append(path)
        else:
            print(f"Pomijam nieobsługiwany plik: {path.name}")
    if not photos:
        if folder == Path("source"):
            raise ValueError("Brak zdjęć w source/. Uruchom bash run.sh --prepare-source.")
        print(f"Brak zdjęć. Dodaj zdjęcia do {folder.resolve()}")
        return 1 if dataset is not None else 0

    if args.engine == "shelfset":
        from shelfset import shelf_predictor
        session = shelf_predictor(args.model)
    else:
        session = nullcontext(load_detector(args))
    errors = 0
    with session as detector:
        for index, path in enumerate(photos, 1):
            print(f"[{index}/{len(photos)}] {path.name}", flush=True)
            item = argparse.Namespace(**vars(args))
            item.image = path
            item.original_name = originals.get(path.name, path.name)
            try:
                process_image(item, detector, dataset)
            except (OSError, ValueError, RuntimeError, SyntaxError, Image.DecompressionBombError) as exc:
                errors += 1
                print(f"Błąd dla {path.name}: {exc}", file=sys.stderr)
    print(f"Przetworzono {len(photos) - errors}/{len(photos)} zdjęć. Błędy: {errors}.")
    return 1 if errors else 0


def export_batch(args):
    from dataset import ShelfDataset, check_refresh, publish_dataset
    target = args.dataset
    if args.image.resolve().is_relative_to(target.resolve()) or (
            args.out and args.out.resolve().is_relative_to(target.resolve())):
        raise ValueError("Katalog --dataset musi być osobny od wejścia i wyników.")
    if target.exists():
        if not args.refresh:
            raise ValueError("Zbiór już istnieje. Użyj --refresh, aby go odświeżyć.")
        check_refresh(target)
    excluded = set()
    for folder in {Path("training").resolve(), target.resolve()}:
        reference = folder / "reference.json"
        if reference.is_file():
            names = json.loads(reference.read_text(encoding="utf-8"))
            if not isinstance(names, dict):
                raise ValueError(f"Niepoprawny plik wzorcowy {reference}")
            excluded.update(names)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Nie publikuj częściowego zbioru po błędzie odczytu lub detekcji.
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "new"
        stage.mkdir()
        dataset = ShelfDataset(stage, args)
        if process_batch(args, dataset, excluded):
            return 1
        dataset.finish()
        publish_dataset(stage, target, args.refresh)
    print(f"Zbiór {target}: {len(dataset.images)} zdjęć, {len(dataset.annotations)} ramek.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, nargs="?", help="Zdjęcie lub katalog dla --batch")
    parser.add_argument("--batch", action="store_true",
                        help="Przetwórz zdjęcia z katalogu source/ (domyślnie ShelfSet)")
    parser.add_argument("--engine", choices=[*BASE_MODELS, "shelfset"])
    parser.add_argument("--split", choices=["train", "val", "test", "all"],
                        help="Wybór części source/ do detekcji w trybie --batch")
    add_device_option(parser)
    parser.add_argument("--out", type=Path, help="Przy --dataset dodatkowo zapisz podglądy i raporty")
    parser.add_argument("--dataset", type=Path, help="Katalog COCO dla --batch z ShelfSet")
    parser.add_argument("--refresh", action="store_true", help="Odbuduj istniejący zbiór ShelfSet z wejścia")
    parser.add_argument("--model", default=None)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--threshold", type=float, default=None,
                        help=f"Próg detekcji (product: {PRODUCT_THRESHOLD}, COCO: 0.35, ShelfSet: 0.25)")
    parser.add_argument("--nms", action="store_true", help="Scalaj duplikaty również na całym zdjęciu")
    parser.add_argument("--skip-cut", action="store_true",
                        help="RT-DETR z --tile: pomijaj ramki ucięte na granicach fragmentów")
    parser.add_argument("--roi", nargs=4, type=int, metavar=("X1", "Y1", "X2", "Y2"),
                        help="Zachowaj ramki ze środkiem w obszarze regału (piksele po korekcie EXIF)")
    parser.add_argument("--tile", type=int, default=0, help="Bok fragmentu w pikselach, 0 = cały obraz")
    args = parser.parse_args()
    if args.refresh and not args.dataset:
        parser.error("--refresh wymaga --dataset.")
    if args.roi:
        x, y, r, b = args.roi
        if not (0 <= x < r and 0 <= y < b):
            parser.error("--roi wymaga 0 <= X1 < X2 oraz 0 <= Y1 < Y2.")
    if args.dataset and (args.roi or args.nms):
        parser.error("--roi i --nms służą do detekcji bez eksportu --dataset.")
    if args.split and (not args.batch or args.dataset):
        parser.error("--split wymaga --batch bez eksportu --dataset.")
    if args.dataset and (not args.batch or args.engine in BASE_MODELS):
        parser.error("--dataset wymaga --batch z silnikiem shelfset.")
    if args.batch:
        args.engine = args.engine or "shelfset"
        args.image = args.image or Path("source")
    else:
        args.engine = args.engine or "rtdetr18"
        args.image = args.image or Path.home()/"Downloads/shelf_1.jpeg"
    if args.skip_cut and (args.engine not in BASE_MODELS or not args.tile):
        parser.error("--skip-cut wymaga RT-DETR z --tile.")
    if not args.dataset and not args.out:
        args.out = Path("results") / args.engine
        if args.split:
            args.out /= args.split
    if args.engine == "shelfset":
        if args.device in ("cuda", "mps"):
            parser.error("ShelfSet używa TensorFlow Lite na CPU. Wybierz --device cpu lub auto.")
        from shelfset import weights
        args.model = args.model or str(weights())
        if args.threshold is None:
            args.threshold = .25
    else:
        folder = product_folder(args.engine, PRODUCT_MODEL)
        base = BASE_MODELS[args.engine]
        args.model = args.model or (str(folder) if has_model(folder) else base)
        if args.threshold is None:
            args.threshold = .35 if args.model == base else PRODUCT_THRESHOLD
    if not 0 <= args.threshold <= 1 or (args.tile and args.tile < 128):
        parser.error("Próg od 0 do 1, fragment od 128 px lub 0.")
    if args.model in BASE_MODELS.values():
        print(f"Model COCO {args.model}. Liczba wykrytych obiektów nie oznacza liczby produktów.")
    if args.batch:
        try:
            return export_batch(args) if args.dataset else process_batch(args)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            parser.error(str(exc))
    if not args.image.is_file():
        parser.error(f"Brak pliku {args.image}")
    try:
        process_image(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
