# Eksporty mobilne

Ten katalog przechowuje wersjonowane eksporty RT-DETR dla Androida i iOS. Obie platformy dostają plik `model.onnx` oraz metadane wejścia, klas i treningu.

Przygotowanie eksportera wykonuje się raz

```bash
.venv/bin/python -m pip install -r requirements-mobile.txt
```

Po treningu eksport obu platform uruchamia się poleceniem

```bash
bash run.sh --mobile-export --engine rtdetr18
```

Pliki trafiają do `mobile/android/<engine>/<wersja>/` i `mobile/ios/<engine>/<wersja>/`. Ostatnia wersja jest wskazana przez `latest.json`. Można wyeksportować tylko jedną platformę przez `--platform android` albo `--platform ios` oraz nadać własną nazwę przez `--version`.

Aktualna aplikacja Flutter ładuje `detector.tflite` przez `tflite_flutter`, więc plik ONNX wymaga jeszcze adaptera opartego o ONNX Runtime Mobile. Samo skopiowanie `model.onnx` do `assets/models/` nie zmieni używanego detektora.
