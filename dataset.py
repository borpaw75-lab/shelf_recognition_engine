"""Eksport propozycji ShelfSet w formacie COCO Detection."""
import json

SPLITS = ("train", "val", "test")


class ShelfDataset:
    def __init__(self, folder, args):
        self.folder = folder
        (folder / "images").mkdir()
        self.images = []
        self.annotations = []
        self.splits = {}
        self.info = dict(source="shelfset", model=args.model, threshold=args.threshold,
                         tile=args.tile, verified=False)

    def add(self, path, image, detections, original_name=None):
        if not detections:
            print(f"Pomijam w zbiorze treningowym (brak detekcji): {path.name}")
            return
        image_id = len(self.images) + 1
        name = f"images/{image_id:06d}.png"
        # Te same piksele po obrocie EXIF, bez ramek i bez ponownej kompresji JPEG.
        image.save(self.folder / name)
        self.images.append(dict(id=image_id, file_name=name, original_name=original_name or path.name,
                                source_name=path.name,
                                width=image.width, height=image.height))
        for det in detections:
            x, y, right, bottom = det["xyxy"]
            w, h = right - x, bottom - y
            self.annotations.append(dict(
                id=len(self.annotations) + 1, image_id=image_id, category_id=1,
                bbox=[x, y, w, h], area=w*h, iscrowd=0, source="shelfset",
                score=det["score"], verified=False))

    def finish(self):
        if not self.images:
            raise ValueError("Brak zdjęć z detekcjami ShelfSet. Nie utworzono zbioru.")
        if self.splits and {im["source_name"] for im in self.images} != set(self.splits):
            raise ValueError("Brakuje detekcji dla zdjęć ze stałego podziału. Zachowano poprzedni zbiór.")
        for split in SPLITS if self.splits else ("train",):
            images = [im for im in self.images if self.splits.get(im["source_name"], "train") == split]
            ids = {im["id"] for im in images}
            info = dict(self.info, split=split) if self.splits else self.info
            data = dict(info=info, images=images,
                        annotations=[a for a in self.annotations if a["image_id"] in ids],
                        categories=[dict(id=1, name="product")])
            (self.folder / f"{split}.json").write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def automatic_images(manifest, split):
    data = json.loads(manifest.read_text(encoding="utf-8"))
    info = data.get("info", {})
    if info.get("split") != split:
        raise ValueError(f"Niezgodny podział zbioru w {manifest}.")
    if (info.get("source") != "shelfset" or info.get("verified") is not False
            or any(a.get("source") != "shelfset" or a.get("verified") is not False
                   for a in data["annotations"])):
        raise ValueError("Zbiór zawiera zweryfikowane lub własne adnotacje. Wybierz inny katalog.")
    return {im["file_name"] for im in data["images"]}


def check_refresh(target):
    """Pozwól zainicjować pusty katalog lub zastąpić kompletny eksport ShelfSet."""
    if target.is_symlink() or not target.is_dir():
        raise ValueError("Oczekiwano katalogu zbioru ShelfSet.")
    manifest = target / "train.json"
    images = target / "images"
    allowed = {"train.json", "val.json", "test.json", "images", "reference.json", "reference.jpg", ".DS_Store"}
    if any(p.is_symlink() or p.name not in allowed or
           not (p.is_dir() if p == images else p.is_file())
           for p in target.iterdir()):
        raise ValueError("Katalog zbioru zawiera dodatkowe pliki. Odświeżanie przerwane.")
    fixed = (target / "val.json").exists() or (target / "test.json").exists()
    if fixed and not all((target / f"{s}.json").is_file() for s in SPLITS):
        raise ValueError("Niekompletny zbiór. Potrzebne są train.json, val.json i test.json.")
    if not manifest.exists():
        # Finder może zostawić .DS_Store nawet po opróżnieniu katalogu.
        if images.exists() and any(
                p.name != ".DS_Store" or p.is_symlink() or not p.is_file()
                for p in images.iterdir()):
            raise ValueError(f"Brak {manifest}, ale {images} zawiera pliki. "
                             "Zachowano je. Wskaż pusty katalog przez --dataset.")
        return
    if not images.is_dir():
        raise ValueError(f"Znaleziono {manifest}, ale brakuje katalogu {images}. "
                         "Wskaż pusty katalog przez --dataset.")
    expected = automatic_images(manifest, "train" if fixed else None)
    if fixed:
        for split in ("val", "test"):
            extra = automatic_images(target / f"{split}.json", split)
            if expected & extra:
                raise ValueError("Zdjęcie występuje w kilku częściach zbioru.")
            expected.update(extra)
    files = list(images.iterdir())
    if (any(p.is_symlink() or not p.is_file() for p in files)
            or expected != {"images/" + p.name for p in files if p.name != ".DS_Store"}):
        raise ValueError("Pliki w images/ nie odpowiadają adnotacjom. Odświeżanie przerwane.")


def publish_dataset(stage, target, refresh):
    import shutil

    if not target.exists():
        stage.rename(target)
        return
    if not refresh:
        raise ValueError("Katalog zbioru już istnieje.")
    check_refresh(target)
    for name in ("reference.json", "reference.jpg"):
        if (target / name).is_file():
            shutil.copy2(target / name, stage / name)
    replace_directory(stage, target)


def replace_directory(stage, target):
    """Podmień sprawdzony katalog dopiero po przygotowaniu wszystkich plików."""
    import shutil
    from uuid import uuid4

    previous = target.with_name(f".{target.name}-{uuid4().hex}")
    target.rename(previous)
    try:
        stage.rename(target)
    except BaseException:
        previous.rename(target)
        raise
    shutil.rmtree(previous)
