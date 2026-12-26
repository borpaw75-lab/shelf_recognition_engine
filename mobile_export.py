"""Eksport wytrenowanego RT-DETR do wersjonowanych paczek Android/iOS."""
import argparse
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

ENGINES = ("rtdetr18",)
PLATFORMS = ("android", "ios")


def _model_files(model):
    required = ("config.json", "preprocessor_config.json", "model.safetensors")
    missing = [name for name in required if not (model / name).is_file()]
    if missing:
        raise ValueError(f"Brakuje plików modelu {model}: {', '.join(missing)}")


def _input_size(model, override):
    if override:
        if override < 32 or override % 32:
            raise ValueError("--size musi być wielokrotnością 32 i mieć co najmniej 32 px.")
        return override
    report = model / "training.json"
    if report.is_file():
        data = json.loads(report.read_text(encoding="utf-8"))
        size = data.get("size", {})
        if size.get("width") != size.get("height"):
            raise ValueError("Mobilny eksport wymaga kwadratowego wejścia modelu.")
        if size.get("width"):
            return int(size["width"])
    return 896


def _export_onnx(model, destination, size):
    try:
        try:
            from optimum.exporters import main_export
        except ImportError:
            from optimum.exporters.onnx import main_export
    except ImportError as exc:
        raise RuntimeError(
            "Brak eksportera ONNX. Zainstaluj go poleceniem "
            ".venv/bin/python -m pip install -r requirements-mobile.txt"
        ) from exc
    main_export(
        model_name_or_path=str(model),
        output=destination,
        task="object-detection",
        opset=17,
        device="cpu",
        no_dynamic_axes=True,
        batch_size=1,
        height=size,
        width=size,
        do_validation=True,
    )
    candidates = sorted(destination.glob("*.onnx"))
    if not candidates:
        raise RuntimeError(f"Eksporter nie utworzył pliku ONNX w {destination}.")
    source = destination / "model.onnx"
    if source not in candidates:
        source = candidates[0]
    if source != destination / "model.onnx":
        source.rename(destination / "model.onnx")


def export_mobile(engine="rtdetr18", model=None, out=Path("mobile"), platform="all",
                  version=None, size=None):
    if engine not in ENGINES:
        raise ValueError(f"Nieznany silnik {engine}. Wybierz: {', '.join(ENGINES)}.")
    model = Path(model) if model else Path("models") / engine
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    _model_files(model)
    size = _input_size(model, size)
    platforms = PLATFORMS if platform == "all" else (platform,)
    version = version or datetime.now().strftime("%Y%m%d_%H%M%S")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", version):
        raise ValueError("--version może zawierać tylko litery, cyfry, kropkę, myślnik i podkreślenie.")
    targets = [out / name / engine / version for name in platforms]
    if any(target.exists() for target in targets):
        raise ValueError(f"Wersja {version} już istnieje. Podaj inną wartość --version.")
    report = {}
    training = model / "training.json"
    if training.is_file():
        report = json.loads(training.read_text(encoding="utf-8"))
    with TemporaryDirectory(prefix=".mobile-export-", dir=str(out.parent)) as temporary:
        exported = Path(temporary) / "onnx"
        exported.mkdir()
        _export_onnx(model, exported, size)
        metadata = dict(
            format="onnx",
            runtime="onnxruntime-mobile",
            onnx_opset=17,
            engine=engine,
            version=version,
            input=dict(shape=[1, 3, size, size], layout="NCHW", dtype="float32",
                       preprocessing="RTDetrImageProcessor RGB, normalized"),
            classes={"0": "product"},
            source_model=str(model),
            training=report,
        )
        for name, target in zip(platforms, targets):
            target.mkdir(parents=True)
            shutil.copy2(exported / "model.onnx", target / "model.onnx")
            for filename in ("config.json", "preprocessor_config.json"):
                shutil.copy2(model / filename, target / filename)
            if training.is_file():
                shutil.copy2(training, target / "training.json")
            (target / "labels.json").write_text(
                json.dumps(metadata["classes"], ensure_ascii=False, indent=2), encoding="utf-8")
            (target / "metadata.json").write_text(
                json.dumps(dict(metadata, platform=name), ensure_ascii=False, indent=2), encoding="utf-8")
            latest = target.parent / "latest.json"
            latest.write_text(json.dumps(dict(engine=engine, platform=name, version=version,
                                              path=str(target)), ensure_ascii=False, indent=2),
                              encoding="utf-8")
    print(f"Utworzono eksport {engine} {version} dla: {', '.join(platforms)}")
    for target in targets:
        print(target / "model.onnx")


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="bash run.sh --mobile-export")
    parser.add_argument("--engine", choices=ENGINES, default="rtdetr18")
    parser.add_argument("--model", type=Path, help="Katalog modelu po treningu")
    parser.add_argument("--out", type=Path, default=Path("mobile"), help="Katalog eksportów")
    parser.add_argument("--platform", choices=("all", *PLATFORMS), default="all")
    parser.add_argument("--version", help="Nazwa wersji, domyślnie data i czas eksportu")
    parser.add_argument("--size", type=int, help="Kwadrat wejścia, domyślnie wartość z training.json")
    args = parser.parse_args()
    try:
        export_mobile(args.engine, args.model, args.out, args.platform, args.version, args.size)
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
