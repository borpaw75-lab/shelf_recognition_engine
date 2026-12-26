"""Dotrenowanie RT-DETR na zbiorze utworzonym przez ShelfSet."""
import argparse
import errno
import json
import math
import os
import random
import re
import shutil
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

from PIL import Image

from detect import (BASE_MODELS, PRODUCT_MODEL, PRODUCT_THRESHOLD, add_device_option,
                    has_model, product_folder, select_device)
from prepare_source import fingerprint


def samples(folder, data=None):
    if data is None:
        data = json.loads((folder / "train.json").read_text(encoding="utf-8"))
    if [(c["id"], c["name"]) for c in data["categories"]] != [(1, "product")]:
        raise ValueError("Oczekiwano kategorii COCO product o id 1.")
    records = {im["id"]: im for im in data["images"]}
    if not records or len(records) != len(data["images"]):
        raise ValueError("Brak zdjęć lub powtórzone identyfikatory.")
    targets = {i: dict(image_id=i, annotations=[]) for i in records}
    for ann in data["annotations"]:
        i = ann["image_id"]
        x, y, w, h = ann["bbox"]
        if (i not in records or ann["category_id"] != 1
                or not (0 <= x < x+w <= records[i]["width"] and
                        0 <= y < y+h <= records[i]["height"])):
            raise ValueError(f"Niepoprawna adnotacja dla zdjęcia {i}.")
        # Transformer numeruje klasy od zera. COCO w pliku zaczyna od 1.
        targets[i]["annotations"].append(dict(ann, category_id=0))
    result = []
    for i, record in records.items():
        path = folder / record["file_name"]
        if not targets[i]["annotations"]:
            raise ValueError(f"Brak ramek dla {path}.")
        with Image.open(path) as image:
            if image.size != (record["width"], record["height"]):
                raise ValueError(f"Niezgodny rozmiar zdjęcia {path}.")
        result.append((path, targets[i]))
    return result


def split_samples(folder, prefix=None):
    """Użyj stałego podziału, a dla starszych zbiorów losowego 80/20."""
    data = json.loads((folder / "train.json").read_text(encoding="utf-8"))
    items = samples(folder, data)
    val_file = folder / "val.json"
    if data.get("info", {}).get("split") or val_file.exists() or (folder / "test.json").exists():
        if prefix:
            raise ValueError("Stały podział wyklucza ręczny wybór --val-prefix.")
        if not val_file.is_file() or not (folder / "test.json").is_file():
            raise ValueError("Brakuje val.json lub test.json w zbiorze ze stałym podziałem.")
        # W trakcie nauki nie wczytujemy zdjęć ani adnotacji testowych.
        val_data = json.loads(val_file.read_text(encoding="utf-8"))
        if data.get("info", {}).get("split") != "train" or val_data.get("info", {}).get("split") != "val":
            raise ValueError("Nieprawidłowe oznaczenie części treningowej lub walidacyjnej.")
        validation = samples(folder, val_data)
        used = {fingerprint(p) for p, _ in items}
        if any(fingerprint(p) in used for p, _ in validation):
            raise ValueError("To samo zdjęcie występuje w treningu i walidacji.")
        return items, validation, None
    if not prefix:
        # Identyczne pliki PNG muszą trafić na tę samą stronę podziału.
        groups = {}
        for index, (path, _) in enumerate(items):
            groups.setdefault(fingerprint(path), []).append(index)
        if len(groups) < 2:
            return items, [], None
        keys = sorted(groups)
        random.Random(42).shuffle(keys)
        target = max(1, round(len(items) * .2))
        selected = set()
        for key in keys:
            if len(selected) >= target:
                break
            if len(selected) + len(groups[key]) <= target:
                selected.update(groups[key])
        if not selected:
            selected.update(min((groups[key] for key in keys), key=len))
    else:
        # Zgodność z wcześniejszymi poleceniami z jawnym --val-prefix.
        names = [im.get("original_name", im["file_name"]) for im in data["images"]]
        selected = {i for i, name in enumerate(names) if name.startswith(prefix)}
    training, validation = [], []
    for i, item in enumerate(items):
        (validation if i in selected else training).append(item)
    if not training or not validation:
        raise ValueError("--val-prefix musi wybrać część zdjęć ze zbioru.")
    if {p.resolve() for p, _ in training} & {p.resolve() for p, _ in validation}:
        raise ValueError("Ten sam plik występuje w treningu i walidacji.")
    return training, validation, prefix


def init_product(model, source):
    """Przenieś jedną klasę bez zmiany warstw regresji ramek."""
    import torch
    from torch import nn
    config = model.config
    if config.id2label == {0: "product"}:
        return "product"
    if source not in config.label2id:
        raise ValueError(f"Brak klasy początkowej {source}. Wskaż --init-label.")
    index = config.label2id[source]

    def one_class(layer):
        head = nn.Linear(layer.in_features, 1)
        with torch.no_grad():
            head.weight.copy_(layer.weight[index:index+1])
            head.bias.copy_(layer.bias[index:index+1])
        return head

    model.model.enc_score_head = one_class(model.model.enc_score_head)
    # Dekoder i model korzystają z tej samej listy klasyfikatorów.
    for i, layer in enumerate(model.class_embed):
        model.class_embed[i] = one_class(layer)
    if config.num_denoising:
        old = model.model.denoising_class_embed
        model.model.denoising_class_embed = nn.Embedding.from_pretrained(
            old.weight.detach()[[index, config.num_labels]], freeze=False, padding_idx=1)
    config.id2label = {0: "product"}
    config.label2id = {"product": 0}
    return source


def count_matches(predictions, annotations):
    from detect import iou
    boxes = []
    for ann in annotations:
        x, y, w, h = ann["bbox"]
        boxes.append([x, y, x+w, y+h])
    hits = 0
    for pred in sorted(predictions, key=lambda p: -p["score"]):
        if not boxes:
            break
        overlap, i = max((iou(pred["xyxy"], box), i) for i, box in enumerate(boxes))
        if overlap >= .5:
            boxes.pop(i)
            hits += 1
    return hits


def validate(model, processor, items):
    from detect import detect_products
    model.eval()
    options = argparse.Namespace(tile=0, threshold=PRODUCT_THRESHOLD)
    hits = predicted = expected = 0
    for path, target in items:
        with Image.open(path) as image:
            predictions = detect_products(image.convert("RGB"), options, (processor, model))
        hits += count_matches(predictions, target["annotations"])
        predicted += len(predictions)
        expected += len(target["annotations"])
    return dict(hits=hits, predicted=predicted, expected=expected,
                f1=2*hits/(predicted + expected))


def save_best(model, processor, out):
    with TemporaryDirectory(dir=out) as tmp:
        model.save_pretrained(tmp, safe_serialization=True)
        processor.save_pretrained(tmp)
        for file in Path(tmp).iterdir():
            file.replace(out / file.name)


def saved_score(folder, device, val, engine="rtdetr18"):
    from detect import load_detector
    options = argparse.Namespace(model=str(folder), engine=engine, device=device, offline=True)
    processor, model = load_detector(options)
    if model.config.id2label != {0: "product"}:
        raise ValueError(f"Model {folder} nie ma jednej klasy product.")
    score = validate(model, processor, val)["f1"]
    if not 0 <= score <= 1:
        raise ValueError("Nieprawidłowy wynik walidacji.")
    return score


def prune_backups(keep, engine="rtdetr18"):
    """Usuń wyłącznie starsze automatyczne kopie po udanej podmianie."""
    expected = {"config.json", "model.safetensors", "preprocessor_config.json", "training.json"}
    for path in keep.parent.iterdir():
        if (path == keep or not re.fullmatch(re.escape(engine) + r"_[0-9]{8}_[0-9]{6}_[0-9]{6}", path.name)
                or path.is_symlink() or not path.is_dir()):
            continue
        files = list(path.iterdir())
        if ({p.name for p in files} - {".DS_Store"} != expected
                or any(p.is_symlink() or not p.is_file() for p in files)):
            print(f"[UWAGA] Zachowano katalog o niestandardowej zawartości: {path}")
            continue
        shutil.rmtree(path)


@contextmanager
def promotion_lock(path):
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as exc:
                    if exc.errno != errno.EACCES:
                        raise
                    sleep(0.1)
                else:
                    break
            try:
                yield
            finally:
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
            yield


def promote_best(candidate, device, val, engine="rtdetr18"):
    if not val:
        print("[BEZ ZMIAN] Brak walidacji. Nie porównano modeli ani nie nadpisano modelu głównego.")
        return False
    current = product_folder(engine, PRODUCT_MODEL)
    current.parent.mkdir(parents=True, exist_ok=True)
    # Drugi równoległy trening musi porównać się z aktualnym zwycięzcą.
    with promotion_lock(current.parent / ".promotion.lock"):
        if current.is_symlink() or (current.exists() and not current.is_dir()):
            raise ValueError(f"Nie można bezpiecznie zastąpić {current}.")
        # Wczytaj zapisaną najlepszą epokę, a nie ostatni stan w pamięci.
        score = saved_score(candidate, device, val, engine)
        previous = saved_score(current, device, val, engine) if has_model(current) else None
        if previous is not None:
            comparison = (f"F1 na walidacji | dotychczasowy {previous:.2%} | nowy {score:.2%} "
                          f"| zmiana {(score - previous) * 100:+.2f}")
            print(comparison.replace(".", ",") + " p.p.")
            if score <= previous:
                reason = "Remis" if score == previous else "Nowy model jest gorszy"
                print(f"[BEZ ZMIAN] {reason}. Nie nadpisano modelu głównego.")
                return False
        with TemporaryDirectory(dir=current.parent) as tmp:
            staged = Path(tmp) / "model"
            shutil.copytree(candidate, staged)
            backup = None
            if previous is not None:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                backup = current.parent / "backups" / f"{engine}_{stamp}"
                if backup.parent.is_symlink() or backup.exists() or backup.is_symlink():
                    raise ValueError(f"Nie można bezpiecznie utworzyć kopii w {backup}.")
                backup.parent.mkdir(exist_ok=True)
                current.rename(backup)
            elif current.exists():
                # Pusty katalog może zawierać metadane Findera.
                current.rename(Path(tmp) / "empty")
            try:
                staged.rename(current)
            except BaseException:
                if backup is not None:
                    backup.rename(current)
                    print("[BŁĄD] Podmiana nie powiodła się. Przywrócono poprzedni model.")
                elif (Path(tmp) / "empty").exists():
                    (Path(tmp) / "empty").rename(current)
                raise
        if backup is not None:
            print(f"Kopia poprzedniego modelu: {backup}")
            try:
                prune_backups(backup, engine)
            except OSError as exc:
                print(f"[UWAGA] Nie udało się usunąć starszej kopii: {exc}")
            print(f"[NADPISANO] Nowy model jest lepszy. Zaktualizowano model główny w {current}")
        else:
            value = f"{score:.2%}".replace(".", ",")
            print(f"[UTWORZONO] Zapisano pierwszy model główny w {current} (F1 {value}).")
        return True


def train(args):
    # PyTorch sprawdza flagę przy imporcie. W 2.7.1 grid_sampler_2d_backward wymaga CPU.
    requested = getattr(args, "device", "auto")
    if requested in ("auto", "mps"):
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import torch
    from detect import load_detector

    device = select_device(requested)
    engine = getattr(args, "engine", "rtdetr18")
    print(f"{engine} · urządzenie {device}", flush=True)
    items, val, prefix = split_samples(args.dataset, args.val_prefix)
    if not val and getattr(args, "temporary", False):
        raise ValueError("Za mało różnych zdjęć do walidacji. Aby zapisać model bez porównania, "
                         "wskaż --out i --no-promote.")
    if not val:
        print("Za mało różnych zdjęć do walidacji. Zapiszę ostatnią epokę.", flush=True)
    torch.manual_seed(42)
    processor, model = load_detector(args, for_training=True)
    source = init_product(model, args.init_label)
    model.to(device)
    if args.size:
        processor.size = {"height": args.size, "width": args.size}
    model.model.backbone.requires_grad_(False)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr, weight_decay=1e-4)
    args.out.mkdir(parents=True)
    report = dict(dataset=str(args.dataset), images=len(items), model=args.model, engine=engine, device=device,
                  init_label=source, size=processor.size, val_prefix=prefix, val_images=len(val),
                  val_threshold=PRODUCT_THRESHOLD,
                  val_files=[str(path.relative_to(args.dataset)) for path, _ in val],
                  max_epochs=args.epochs, patience=args.patience, lr=args.lr,
                  mean_train_loss=[], validation=[], best_epoch=0, best_f1=None)
    print(f"Trening {len(items)}, walidacja {len(val)}, klasa początkowa {source}", flush=True)
    if val:
        report["baseline"] = validate(model, processor, val)
        print("Przed treningiem", report["baseline"], flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.model.backbone.eval()
        for layer in model.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.eval()
        total = 0.0
        for step, index in enumerate(torch.randperm(len(items)).tolist(), 1):
            path, target = items[index]
            with Image.open(path) as image:
                inputs = processor(images=image.convert("RGB"), annotations=target, return_tensors="pt")
            if device != "cpu":
                labels = inputs.pop("labels")
                inputs = inputs.to(device)
                inputs["labels"] = [{k: v.to(device) for k, v in label.items()} for label in labels]
            optimizer.zero_grad(set_to_none=True)
            loss = model(**inputs).loss
            if not torch.isfinite(loss):
                raise ValueError(f"Nieskończona lub nieokreślona strata dla {path}.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item()
            print(f"Epoka {epoch}/{args.epochs}, zdjęcie {step}/{len(items)}, strata {loss.item():.4f}", flush=True)
        report["epochs"] = epoch
        report["mean_train_loss"].append(total / len(items))
        if val:
            metrics = validate(model, processor, val)
            report["validation"].append(metrics)
            print(f"Walidacja {epoch}: {metrics}", flush=True)
            if report["best_f1"] is None or metrics["f1"] > report["best_f1"]:
                save_best(model, processor, args.out)
                report.update(best_epoch=epoch, best_f1=metrics["f1"])
        elif epoch == args.epochs:
            save_best(model, processor, args.out)
            report["best_epoch"] = epoch
        stop = bool(val) and epoch - report["best_epoch"] >= args.patience
        report["early_stopped"] = stop and epoch < args.epochs
        (args.out / "training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if stop:
            print("Brak poprawy na walidacji, koniec treningu.")
            break
    if getattr(args, "temporary", False):
        print(f"Porównuję z modelem głównym. Najlepsza epoka: {report['best_epoch']}")
    else:
        print(f"Zapisano model {engine}: {args.out}, epoka {report['best_epoch']}")
    if getattr(args, "promote", False):
        del model, optimizer, loss
        promote_best(args.out, device, val, engine)
    else:
        print("[BEZ ZMIAN] Opcja --no-promote wyłączyła porównanie i podmianę modelu głównego.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Katalog z train.json i images/")
    parser.add_argument("--out", type=Path, help="Zachowaj też kandydata w nowym katalogu (domyślnie tymczasowy)")
    parser.add_argument("--no-promote", dest="promote", action="store_false",
                        help="Zapisz tylko kandydata, bez aktualizacji modelu głównego")
    parser.add_argument("--engine", choices=list(BASE_MODELS), default="rtdetr18",
                        help="Silnik trenowany niezależnie (domyślnie rtdetr18)")
    parser.add_argument("--model", help="Wagi początkowe zgodne z wybranym silnikiem")
    parser.add_argument("--offline", action="store_true")
    add_device_option(parser)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--init-label", default="bottle", help="Klasa bazowa dla product")
    parser.add_argument("--size", type=int, help="Bok wejścia w px (domyślnie 896 dla bazowego RT-DETR)")
    parser.add_argument("--val-prefix", help="Ręczny wybór walidacji po prefiksie oryginału (domyślnie losowe 20%%)")
    parser.add_argument("--patience", type=int, default=2, help="Liczba epok bez poprawy F1")
    args = parser.parse_args()
    args.model = args.model or BASE_MODELS[args.engine]
    if args.size is None and args.model == BASE_MODELS[args.engine]:
        args.size = 896
    if args.epochs < 1 or not 0 < args.lr < math.inf:
        parser.error("Liczba epok i tempo uczenia muszą być dodatnie i skończone.")
    if args.patience < 1:
        parser.error("--patience musi wynosić co najmniej 1.")
    if args.size is not None and (args.size < 256 or args.size % 32):
        parser.error("--size musi być wielokrotnością 32 od 256 px.")
    args.temporary = args.out is None
    if args.temporary and not args.promote:
        parser.error("--no-promote wymaga --out, aby zachować wynik treningu.")
    if args.out is not None:
        if any(args.out.resolve().is_relative_to(product_folder(key, PRODUCT_MODEL).resolve())
               for key in BASE_MODELS):
            parser.error("--out musi być poza katalogami modeli głównych.")
        if args.out.resolve().is_relative_to((PRODUCT_MODEL.parent / "backups").resolve()):
            parser.error("--out musi być poza katalogiem automatycznych kopii zapasowych.")
        if args.out.exists() or args.out.is_symlink():
            parser.error("Wybierz nowy katalog --out, żeby zachować poprzedni model.")
    try:
        if args.temporary:
            PRODUCT_MODEL.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=PRODUCT_MODEL.parent, prefix=".trening-") as tmp:
                args.out = Path(tmp) / "kandydat"
                train(args)
            print("Usunięto tymczasowy katalog treningu.")
        else:
            train(args)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
