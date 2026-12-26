"""Kopiowanie zdjęć z input/ do source/ w losowej kolejności."""
import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from dataset import replace_directory

PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp", ".tif", ".tiff", ".avif"}
MANIFEST = ".source.json"


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_records(folder, *, replacing=False):
    """Odtwórz nazwy oryginałów i chroń pliki spoza poprzedniego importu."""
    manifest = folder / MANIFEST
    if not replacing and not manifest.exists():
        return {}
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError(f"Oczekiwano zwykłego katalogu {folder}.")
    files = [p for p in folder.iterdir() if p.name != ".DS_Store"]
    if not files:
        return {}
    if any(p.is_symlink() or not p.is_file() for p in files) or not manifest.is_file():
        raise ValueError(f"Katalog {folder} zawiera własne pliki. Przerwano.")
    records = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    if {p.name for p in files} != set(records) | {MANIFEST}:
        raise ValueError(f"Zawartość {folder} nie zgadza się z {MANIFEST}.")
    for path in files:
        if path != manifest and fingerprint(path) != records[path.name]["sha256"]:
            raise ValueError(f"Plik {path} został zmieniony. Przerwano.")
    if any("split" in row for row in records.values()):
        if {row.get("split") for row in records.values()} != {"train", "val", "test"}:
            raise ValueError("Niepełny podział zdjęć w source/.source.json.")
        if len({row["sha256"] for row in records.values()}) != len(records):
            raise ValueError("Powtarzające się zdjęcia w stałym podziale.")
    return records


def source_names(folder, *, replacing=False):
    return {name: row["original_name"] for name, row in source_records(folder, replacing=replacing).items()}


def prepare_source(seed=42, *, all_input=False):
    folder, target = Path("input"), Path("source")
    if not folder.is_dir() or folder.resolve().is_relative_to(target.resolve()):
        raise ValueError("Potrzebny jest osobny katalog input/ ze zdjęciami.")
    if target.exists() or target.is_symlink():
        existing = source_records(target, replacing=True)
        if not all_input and any("split" in row for row in existing.values()):
            print(f"Zachowano stały podział {len(existing)} zdjęć w source/. "
                  "Opcja --all-input zastąpi go całą zawartością input/.")
            return
    photos = [p for p in folder.iterdir() if p.is_file() and not p.name.startswith(".")
              and p.suffix.lower() in PHOTO_EXTENSIONS]
    if not photos:
        raise ValueError("Brak zdjęć w input/. Zachowano dotychczasowe source/.")
    # Stabilna kolejność startowa niezależna od nazw sklepów i kolejności na dysku.
    digests = {p: fingerprint(p) for p in photos}
    photos.sort(key=lambda p: (digests[p], p.name))
    random.Random(seed).shuffle(photos)
    records = {f"img{number:05d}{p.suffix.lower()}": dict(original_name=p.name, sha256=digests[p])
               for number, p in enumerate(photos, 1)}
    manifest = json.dumps(dict(seed=seed, files=records), indent=2, ensure_ascii=False)
    if target.exists():
        if (target / MANIFEST).is_file() and (target / MANIFEST).read_text(encoding="utf-8") == manifest:
            print(f"Zdjęcia w source/ są aktualne ({len(photos)} plików, seed={seed}).")
            return
    with TemporaryDirectory(dir=".") as tmp:
        stage = Path(tmp) / "source"
        stage.mkdir()
        for name, row in records.items():
            photo = folder / row["original_name"]
            shutil.copyfile(photo, stage / name)
            if fingerprint(stage / name) != row["sha256"]:
                raise ValueError(f"Zawartość {photo} zmieniła się podczas kopiowania.")
        (stage / MANIFEST).write_text(manifest, encoding="utf-8")
        if target.exists():
            source_names(target, replacing=True)
            replace_directory(stage, target)
        else:
            stage.rename(target)
    print(f"Przygotowano source/ (liczba zdjęć: {len(photos)}, seed={seed}). Mapa nazw: source/{MANIFEST}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="bash run.sh --prepare-source")
    parser.add_argument("--seed", type=int, default=42, help="Ziarno losowania kolejności (domyślnie 42)")
    parser.add_argument("--all-input", action="store_true", help="Zastąp stały podział zdjęciami z całego input/")
    args = parser.parse_args()
    try:
        prepare_source(args.seed, all_input=args.all_input)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
