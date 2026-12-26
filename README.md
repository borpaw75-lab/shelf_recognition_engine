# Shelf Recognition Engine

Lokalna detekcja produktów na zdjęciach regałów. Projekt korzysta z Pythona 3.11 i środowiska `.venv`. Uruchamiaj polecenia z katalogu projektu. Skrypt `run.sh` instaluje wymagane zależności przy pierwszym uruchomieniu lub po zmianie `requirements.txt`. Do pracy offline przygotuj wcześniej zależności i wagi.

W natywnym PowerShellu możesz uruchamiać pliki `.py` przez interpreter projektu albo użyć `.\run.ps1`, który ma ten sam wybór skrótów co `run.sh`. Zobacz [polecenia dla Windows z NVIDIA](#windows-z-powershellem-i-nvidia). `bash run.sh` wymaga powłoki Bash, np. w WSL.

## Urządzenie

Dla RT-DETR `--device auto` jest domyślne podczas detekcji, treningu i walidacji. Sprawdza kolejno CUDA, MPS i CPU. Opcje `--device cuda` i `--device mps` wymagają dostępności wskazanego GPU. `--device cpu` wymusza procesor. Wybrane urządzenie widać w konsoli oraz w polu `device` raportu JSON i `training.json`.

Podczas treningu na MPS skrypt przed importem PyTorch domyślnie ustawia `PYTORCH_ENABLE_MPS_FALLBACK=1`. W wersji 2.7.1 ostrzeżenie o `grid_sampler_2d_backward` oznacza wykonanie tej operacji na CPU. ShelfSet działa przez TensorFlow Lite na CPU.

### Trening RT-DETR-R18 na NVIDIA

Poniższe polecenia są dla Linuksa i WSL 2. Instrukcja dla PowerShella znajduje się niżej. Na komputerze docelowym zainstaluj sterownik NVIDIA z obsługą CUDA i przygotuj Python 3.11. Sprawdź widoczność karty poleceniem `nvidia-smi`. [Konfiguracja CUDA w WSL 2](https://learn.microsoft.com/en-us/windows/ai/directml/gpu-cuda-in-wsl)

Skopiuj projekt i katalog `training_dataset/`. W katalogu projektu utwórz lokalne środowisko `.venv` i zainstaluj PyTorch z CUDA. Poniższe polecenia używają oficjalnego pakietu CUDA 12.6 dla PyTorch 2.7.1, odpowiedniego dla RTX 3060 ze zgodnym sterownikiem. [Pakiety PyTorch 2.7.1](https://pytorch.org/get-started/previous-versions/#v271)

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
.venv/bin/python -c 'import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CUDA niedostępna")'
```

Jeśli polecenie wypisze nazwę karty, uruchom trening. `run.sh` doinstaluje pozostałe zależności, a przy pierwszym uruchomieniu trening pobierze wagi bazowe. Gdy wagi są już w lokalnej pamięci podręcznej, możesz dodać `--offline`.

```bash
bash run.sh --train training_dataset --engine rtdetr18 --device cuda --epochs 20 --patience 5
```

W konsoli pojawi się `rtdetr18 · urządzenie cuda`. Wagi modelu zapisane w formacie `.safetensors` można przenieść między komputerem z NVIDIA i Makiem.

### Windows z PowerShellem i NVIDIA

Wersje poleceń dla PowerShella są pod przykładami dla Bash w kolejnych sekcjach. Uruchamiaj je w katalogu projektu. Wymagają środowiska `.venv` z Pythonem 3.11. PyCharm może używać interpretera `.venv\Scripts\python.exe`.

Na komputerze ze sterownikiem 536.23 użyj oficjalnych pakietów z CUDA 11.8. Zawierają biblioteki potrzebne do uruchomienia PyTorch na GPU.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.zeros(1, device='cuda'), torch.cuda.get_device_name(0))"
```

Do pracy offline umieść `config.json`, `preprocessor_config.json` i `model.safetensors` z [PekingU/rtdetr_r18vd](https://huggingface.co/PekingU/rtdetr_r18vd/tree/main) w `models/base/rtdetr18`. Każdy zbiór zawiera `train.json`, `val.json`, `test.json` i katalog `images/` bezpośrednio w `training/` lub `training_dataset/`.

Sprawdź detekcję i uruchom trening na większym zbiorze. Podaj ścieżkę do istniejącego zdjęcia, jeśli ma inną nazwę niż w przykładzie.

```powershell
.\.venv\Scripts\python.exe detect.py training_dataset/images/000001.jpg --engine rtdetr18 --device cuda --offline --model models/base/rtdetr18 --threshold 0.35 --out results/check_windows_cuda
.\.venv\Scripts\python.exe train.py training_dataset --engine rtdetr18 --device cuda --offline --model models/base/rtdetr18 --size 896 --epochs 20 --patience 5 --no-promote --out "models/windows_rtdetr18_$(Get-Date -Format yyyyMMdd_HHmmss)"
```

Aby uruchomić jedną epokę na mniejszym zbiorze i zapisać osobny model, wykonaj

```powershell
.\.venv\Scripts\python.exe train.py training --engine rtdetr18 --device cuda --offline --model models/base/rtdetr18 --size 896 --epochs 1 --no-promote --out "models/windows_rtdetr18_1ep_$(Get-Date -Format yyyyMMdd_HHmmss)"
```

ShelfSet działa na CPU i wymaga pliku `models/shelf_android.tflite`. W PowerShellu doinstaluj interpreter LiteRT.

```powershell
.\.venv\Scripts\python.exe -m pip install ai-edge-litert
```

Loader ShelfSet na macOS może użyć biblioteki C z `tflite_flutter`, a na Windows i Linuxie korzysta z `ai-edge-litert`. Możesz też wskazać własną bibliotekę natywną przez `TFLITE_C_LIB`, np.

```powershell
$env:TFLITE_C_LIB = "C:\ścieżka\tensorflowlite_c.dll"
```

Przykłady z wrapperem PowerShell:

```powershell
.\run.ps1 --panel
.\run.ps1 --train training_general --engine rtdetr18 --device cuda --offline
```

## Przeglądanie i usuwanie zdjęć

```bash
bash run.sh --panel
```

```powershell
.\.venv\Scripts\python.exe panel.py
```

Panel otworzy się w przeglądarce pod adresem [127.0.0.1:8765](http://127.0.0.1:8765/). Działa lokalnie i wyświetla zdjęcia bezpośrednio z `input/`. Ponowne wywołanie tej samej komendy otworzy działający panel. Serwer zatrzymasz przez Ctrl+C w terminalu, w którym został uruchomiony. Opcja `--no-open` wyłącza automatyczne otwieranie przeglądarki. Jeśli port zajmuje inny program, dodaj `--port 0`, aby wybrać wolny port i wypisać adres.

- Przechodź między zdjęciami strzałkami ← i →, kółkiem myszy lub klikając miniatury. Kliknij zdjęcie lub naciśnij spację, aby je powiększyć lub dopasować do okna.
- Przycisk **Usuń** oraz klawisze Delete i Backspace przenoszą bieżące zdjęcie do lokalnego kosza `input/.kosz/`. **Cofnij** przywraca ostatnie zdjęcie. W zakładce **Kosz** możesz też przywrócić starsze zdjęcia, również po restarcie panelu.
- Po dodaniu zdjęć do `input/` kliknij ikonę odświeżania. Po zakończeniu selekcji ponownie przygotuj `source/` i odśwież zbiór treningowy, jeśli chcesz uwzględnić zmiany w następnym treningu. Panel nie zmienia wcześniejszych kopii i adnotacji.

## Stały podział 600 / 100 / 100

Obecna selekcja obejmuje 800 zdjęć w `source/`. Podział jest zapisany w polu `split` każdego pliku w `source/.source.json`. Katalog `training/images/` zawiera obrazy PNG dla wszystkich trzech części.

| Zastosowanie | Zdjęcia | Adnotacje ShelfSet |
|---|---:|---|
| Uczenie | 600 | `training/train.json` |
| Walidacja i porównywanie modeli | 100 | `training/val.json` |
| Oddzielny test | 100 | `training/test.json` |

Polecenia dla tego zbioru są w sekcji [Ponowny trening](#ponowny-trening). Program nie używa zdjęć ani ramek testowych podczas uczenia i wyboru modelu. Pliki testowe mają automatyczne adnotacje ShelfSet. Przed oceną jakości detekcji warto je sprawdzić ręcznie. Zwykła detekcja `--batch` obejmuje wszystkie 800 plików.

W `results/selekcja_800/podzial.csv` znajduje się lista wybranych zdjęć. W `odrzucone.csv` zapisano przyczyny odrzucenia i położenie plików. W `results/selekcja_800/archiwum/` są poprzednie wersje `source/` i `training/` oraz oryginały, które miały już identyczną kopię w koszu panelu.

**Przy stałym podziale** zwykłe `--prepare-source` chroni wybraną listę przed zastąpieniem całą zawartością `input/`. Zmiany w panelu nie zmieniają tej listy. Odświeżenie adnotacji przez `--dataset training --refresh` z domyślnego `source/` zachowuje podział. Jeśli brakuje detekcji choćby dla jednego z wybranych zdjęć, poprzedni zbiór pozostaje na miejscu.

## Przygotowanie zdjęć bez stałego podziału

Opcja `--all-input` dodana do polecenia przygotowania zdjęć zastępuje bieżącą selekcję wszystkimi zdjęciami z `input/`. Używaj jej tylko przy świadomej rezygnacji ze stałego podziału. Po ponownym eksporcie takiej partii wcześniejsze zdjęcia testowe mogą trafić do treningu.

Umieść oryginały w `input/`. Po każdej zmianie zawartości tego katalogu wykonaj

```bash
bash run.sh --prepare-source
```

```powershell
.\.venv\Scripts\python.exe prepare_source.py
```

Program losowo miesza wszystkie obsługiwane zdjęcia i kopiuje je bez zmiany zawartości do `source/`. Nadaje im kolejne nazwy, np. `img00001.jpeg`, `img00002.jpeg`. Zachowuje format plików i oryginały w `input/`. Mapa `source/.source.json` łączy nowe nazwy z oryginałami.

Przy tych samych zdjęciach domyślne ziarno 42 daje tę samą numerację. Aby uzyskać inną kolejność, dodaj `--seed 123`. Zmiana zestawu zdjęć lub ziarna może zmienić przypisanie numerów. Po przygotowaniu nowej partii odśwież zbiór treningowy. Do porównań obu modeli użyj tej samej wersji `source/` i osobnych katalogów wynikowych. Kolejne przygotowanie zastępuje poprzednie kopie, a w razie wykrycia dodatkowych lub zmienionych plików w `source/` program przerywa operację.

## Wybór detektora

| Model | `--engine` | Model po treningu | Wyniki detekcji |
|---|---|---|---|
| [RT-DETR-R18](https://huggingface.co/PekingU/rtdetr_r18vd) | `rtdetr18` | `models/rtdetr18/` | `results/rtdetr18/` |
| ShelfSet | `shelfset` | Generuje adnotacje | `results/shelfset/` |

RT-DETR-R18 korzysta z obrazów i adnotacji COCO w `training/`. Wagi bazowe są pobierane do lokalnej pamięci podręcznej Hugging Face. Na nowym komputerze przy pierwszym uruchomieniu pomiń `--offline`. Dopóki katalog modelu jest pusty, detekcja używa bazowych klas COCO z progiem 0,35. Po treningu wykrywa klasę `product` z domyślnym progiem 0,15.

## Detekcja

Porównanie po treningu na tych samych 100 zdjęciach walidacyjnych

```bash
bash run.sh --batch --engine rtdetr18 --split val --offline
bash run.sh --batch --engine shelfset --split val --offline
```

```powershell
.\.venv\Scripts\python.exe detect.py --batch --engine rtdetr18 --device cuda --split val --offline
.\.venv\Scripts\python.exe detect.py --batch --engine shelfset --split val --offline
```

`--split val` wybiera walidację, `--split test` wydzielony test, `--split train` zdjęcia treningowe, a `--split all` cały katalog. Każda opcja zapisuje wyniki w odpowiednim podkatalogu, np. `results/rtdetr18/val/`. Podział jest odczytywany z `source/.source.json`. Opcja `--out` wskazuje dokładny katalog wynikowy. Bez `--split` zachowane jest dotychczasowe działanie i układ wyników.

Domyślnie wszystkie silniki w trybie `--batch` czytają z `source/`. Aby uruchomić wybrany model RT-DETR na całych zdjęciach, wykonaj

```bash
bash run.sh --batch --engine rtdetr18 --offline
```

```powershell
.\.venv\Scripts\python.exe detect.py --batch --engine rtdetr18 --device cuda --offline
```

Program używa lokalnego modelu `models/rtdetr18/` (896 × 896 px, klasa `product`, próg 0,15). Jeśli trening zapisał kandydata w osobnym katalogu, dodaj `--model` ze ścieżką do tego katalogu. Opcja `--threshold 0.35` zmienia próg na jedno uruchomienie. Standardowo program nie dzieli zdjęć na fragmenty, nie ogranicza obszaru i nie stosuje dodatkowego NMS. Wyniki zapisuje w `results/rtdetr18/`.

Samo `--batch` uruchamia ShelfSet z progiem 0,25 i zapisuje wyniki w `results/shelfset/`. Przy pojedynczym zdjęciu domyślnym silnikiem jest RT-DETR-R18. Bez ścieżki do zdjęcia program wybiera `~/Downloads/shelf_1.jpeg`.

```bash
bash run.sh --batch --engine shelfset --offline
bash run.sh source/img00001.jpeg --offline
bash run.sh source/img00001.jpeg --engine shelfset --offline
```

```powershell
.\.venv\Scripts\python.exe detect.py --batch --engine shelfset --offline
.\.venv\Scripts\python.exe detect.py source/img00001.jpeg --offline
.\.venv\Scripts\python.exe detect.py source/img00001.jpeg --engine shelfset --offline
```

W trybie partii możesz wskazać katalog po `--batch`. Skrypt pomija podkatalogi i ukryte pliki. Obsługuje JPG, JPEG, JFIF, PNG, WebP, BMP, TIF, TIFF i AVIF. Po błędzie zdjęcia przetwarza kolejne, a na końcu zwraca kod 1.

Każde zdjęcie otrzymuje podgląd JPG i raport JSON. W trybie partii nazwa zawiera oryginalne rozszerzenie. Raport zawiera klasę, ocenę detektora i `xyxy` w pikselach po korekcie EXIF. Ocena dotyczy klasy obiektu. Nie określa SKU ani stanu zapasów. Kolejne uruchomienie w tym samym katalogu nadpisuje wyniki o tych samych nazwach. Do porównań podawaj osobne `--out`.

## Tworzenie i odświeżanie zbioru

Po przygotowaniu `source/` uruchom ShelfSet

```bash
bash run.sh --batch --engine shelfset --offline --dataset training --refresh
```

```powershell
.\.venv\Scripts\python.exe detect.py --batch --engine shelfset --offline --dataset training --refresh
```

ShelfSet zapisuje obrazy po korekcie EXIF bez ramek w `training/images/` i adnotacje COCO w `training/train.json`. Adnotacje zawierają ramkę [x, y, szerokość, wysokość], ocenę, źródło i `verified: false`. Kategoria `product` ma ID 1 w COCO i 0 w modelu. Eksport pomija zdjęcia bez detekcji. Jeśli potrzebujesz też podglądów JPG i raportów JSON, dodaj `--out results/shelfset`.

Polecenie tworzy zbiór lub odbudowuje go z aktualnej zawartości `source/`. Nie musisz wcześniej usuwać plików. Z opcją `--refresh` możesz też zacząć od pustego katalogu `training/`. Program sam utworzy `train.json`, który później służy detektorom do powiązania zdjęć z ramkami produktów.

Przy zastępowaniu istniejącego zbioru program sprawdza poprzedni `train.json`, żeby chronić ręcznie zweryfikowane adnotacje i dodatkowe pliki. Jeśli brakuje `train.json`, a w `images/` są zdjęcia, eksport zatrzyma się bez ich usuwania. Bez `--refresh` program odmawia zastąpienia istniejącego katalogu. Po błędzie przetwarzania lub braku ramek poprzedni zbiór pozostaje na miejscu.

Eksport pomija zdjęcia wymienione w `training/reference.json` i w `reference.json` katalogu docelowego. Uwzględnia nazwy oryginałów dzięki mapie w `source/`. W `train.json` pole `original_name` wskazuje oryginał, a `source_name` wskazuje kopię. Odświeżanie zachowuje `reference.json` i `reference.jpg`. Zwykła detekcja obejmuje wszystkie zdjęcia.

### Konwersja zbioru YOLO

Zbiór YOLO z katalogami `images/` i `labels/` można przekonwertować do formatu używanego przez trening RT-DETR

```bash
bash run.sh --yolo-to-coco dataset
```

```powershell
.\.venv\Scripts\python.exe yolo_to_coco.py dataset
```

Procedura zapisuje wynik w `training_dataset/`. Tworzy tam `images/`, `train.json`, `val.json` i `test.json`. Jeśli zbiór zawiera `train.txt`, `val.txt` i `test.txt`, zachowuje ten stały podział; w przeciwnym razie losuje go powtarzalnie dla `--seed 42` (około 80/10/10). Obsługiwane są adnotacje YOLO z ramkami oraz wielokątami. Ramki wychodzące minimalnie poza zdjęcie są przycinane do jego granic. Bez `data.yaml` przyjmowana jest jedna klasa `product`; jeśli plik istnieje, musi opisywać jedną klasę.

Przy ponownym generowaniu istniejący katalog trzeba jawnie zastąpić

```bash
bash run.sh --yolo-to-coco dataset --out training_dataset --refresh
```

```powershell
.\.venv\Scripts\python.exe yolo_to_coco.py dataset --out training_dataset --refresh
```

## Ponowny trening

Trening korzysta z `training/train.json` i przy stałym podziale z osobnego `training/val.json`. W każdej epoce program miesza kolejność zdjęć treningowych. Tylko dla zbiorów bez stałego podziału odkłada losowo około 20% zdjęć do walidacji. Losowanie zależy od zawartości plików PNG i stałego ziarna 42. Identyczne pliki PNG trafiają do tej samej części.

```bash
bash run.sh --train training --engine rtdetr18 --offline --device auto
```

```powershell
.\.venv\Scripts\python.exe train.py training --engine rtdetr18 --device cuda --offline --model models/base/rtdetr18 --size 896
```

Trening korzysta z bazowych wag RT-DETR-R18 COCO. Program przenosi wagi klasy `bottle` na `product`. Używa wejścia 896 × 896, optymalizatora AdamW, `--lr 0.00001`, maksymalnie 5 epok i `--patience 2`. Trenuje po jednym obrazie z zamrożonym backbone i statystykami BatchNorm. Opcja `--init-label` zmienia klasę początkową, a `--size` pozwala wybrać bok wejścia w wielokrotnościach 32 px.

### Eksport mobilny

Po treningu można utworzyć wersjonowane paczki ONNX dla Androida i iOS. Jeśli trening zapisał kandydata w osobnym katalogu, przekaż jego ścieżkę w `--model`. Eksporter wymaga dodatkowych zależności instalowanych osobno.

```bash
.venv/bin/python -m pip install -r requirements-mobile.txt
bash run.sh --mobile-export --engine rtdetr18
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-mobile.txt
.\.venv\Scripts\python.exe mobile_export.py --engine rtdetr18
```

Wyniki są zapisywane w `mobile/android/<engine>/<wersja>/` i `mobile/ios/<engine>/<wersja>/`. Każdy katalog zawiera `model.onnx`, konfigurację preprocessingu, `labels.json`, `metadata.json` oraz kopię `training.json`. Ten sam ONNX jest przenośny między Androidem i iOS. Obecna aplikacja Flutter używa `tflite_flutter`, więc przed użyciem RT-DETR w aplikacji trzeba dodać adapter ONNX Runtime Mobile.

#### Podgląd na trzech losowych zdjęciach

Podgląd uruchamia najnowszy eksport ONNX lokalnie przez ONNX Runtime na CPU. Losuje trzy zdjęcia z `training/test.json` i zapisuje obrazy z ramkami oraz raporty JSON w nowym katalogu pod `results/`.

```bash
.venv/bin/python mobile_preview.py
```

```powershell
.\.venv\Scripts\python.exe mobile_preview.py
```

Opcja `--model` wybiera katalog konkretnego eksportu, `--dataset` wskazuje inny zbiór z `test.json`, a `--seed 42` pozwala powtórzyć losowanie.

Przy wyborze najlepszej epoki i porównaniu modeli program liczy F1 przy progu 0,15 i IoU co najmniej 0,50. Po dwóch kolejnych epokach bez poprawy kończy trening. Zapisuje najlepsze wagi, konfigurację, procesor i `training.json` z polem `val_threshold`. Walidacja mierzy zgodność z propozycjami ShelfSet. Do oceny używaj osobnych zdjęć z ręcznymi oznaczeniami.

Domyślnie program trenuje w katalogu tymczasowym. Następnie wczytuje najlepszą epokę i model główny tego samego silnika, porównuje ich F1 na tych samych zdjęciach walidacyjnych i wypisuje decyzję w terminalu. Tylko przy wyższym F1 zastępuje główny model. W `models/backups/` zostawia po jednej kopii poprzedniego modelu dla każdego silnika. Każda kopia ma prefiks odpowiadający nazwie silnika. Starsze kopie usuwa dopiero po udanej podmianie. Katalogi z dodatkowymi plikami pozostają bez zmian.

Przy remisie i gorszym wyniku model główny i kopia pozostają bez zmian. Katalog tymczasowy jest usuwany po zakończeniu treningu. Jeśli modelu głównego jeszcze nie ma, pierwszy kandydat z walidacją zostaje modelem głównym.

Opcjonalne `--out` zachowuje kandydata w nowym katalogu poza katalogami obu modeli głównych i `models/backups/`, niezależnie od wyniku porównania. Aby zapisać osobny eksperyment bez podmiany modelu głównego, użyj obu opcji

```bash
bash run.sh --train training --offline --device auto --no-promote --out models/eksperyment
bash run.sh --batch --engine rtdetr18 --model models/eksperyment --offline --out results/eksperyment
```

```powershell
.\.venv\Scripts\python.exe train.py training --offline --device cuda --model models/base/rtdetr18 --size 896 --no-promote --out models/eksperyment
.\.venv\Scripts\python.exe detect.py --batch --engine rtdetr18 --device cuda --model models/eksperyment --offline --out results/eksperyment
```

Model trenowany na dawnym zbiorze `training_new` korzystał również ze zdjęć z Kłodzka. Nie stanowią one dla niego niezależnego testu. Archiwum `results/training_new.json` zawiera adnotacje z tego treningu. Pole `original_name` wskazuje oryginał w `input/`. Ścieżki `file_name` dotyczyły usuniętych kopii PNG.

Lista plików walidacyjnych trafia do `training.json` jako `val_files`. Przy mniej niż dwóch różnych obrazach domyślny trening zatrzymuje się przed rozpoczęciem uczenia. Z jawnym `--out` program zapisuje wtedy ostatnią epokę bez walidacji i pozostawia model główny bez zmian. Dla zgodności ze starszymi poleceniami jawne podanie `--val-prefix` zastępuje losowanie wyborem po początku oryginalnej nazwy pliku.

## Modele i parametry opcjonalne

- `--model` ma pierwszeństwo. Wagi muszą pasować do wybranego `--engine`. Własny model wymaga formatu Hugging Face RTDetrForObjectDetection z konfiguracją, procesorem i wagami safetensors. Przy dotrenowaniu lokalnego modelu product program zachowuje jego klasyfikatory i rozdzielczość, a optymalizator tworzy od nowa.
- `--threshold` zmienia próg detekcji. Opcja `--tile` włącza analizę nakładających się fragmentów i NMS przy IoU ponad 0,55. `--skip-cut` przy RT-DETR z fragmentami odrzuca ramki blisko wewnętrznych granic fragmentów. ShelfSet robi to automatycznie.
- `--nms` i `--roi X1 Y1 X2 Y2` są opcjonalne przy detekcji bez eksportu zbioru. Obszar ROI zachowuje ramki ze środkiem w prostokącie w pikselach po korekcie EXIF.
- [ShelfSet](https://github.com/ShelfSet/shelf-object-detector) wymaga `models/shelf_android.tflite` lub ścieżki w `--model`. Program szuka też wag w projekcie Flutter `~/services/shelf_recognition_app`. Obsługuje eksport RGB float32 1280 × 1280 z wynikiem [1,300,6]. Na tym Macu wykorzystuje bibliotekę TensorFlow Lite C z tflite_flutter 0.12.1. Możesz wskazać zaufaną bibliotekę przez `TFLITE_C_LIB` lub użyć ai-edge-litert.
- Lokalne zbiory, modele i wyniki są pomijane przez Git. Zachowaj ich kopię przy przenoszeniu projektu. Przed wykorzystaniem komercyjnym zweryfikuj licencje kodu, wag, danych oraz prawa do użycia adnotacji.

Testy uruchom poleceniem `.venv/bin/python -m unittest -v` w Bash lub `.\.venv\Scripts\python.exe -m unittest -v` w PowerShellu.
