# Shelf Recognition Engine — kontekst dla Codexa w PyCharmie

Stan przekazania z 24 grudnia 2026. Przy kolejnych zadaniach sprawdzaj bieżący kod i README. Poniższe plany opisują kierunek, nie są poleceniem wdrożenia wszystkiego.

## Sposób pracy

- Rozmawiaj po polsku. Pracuj bezpośrednio w otwartym projekcie Python /Users/bp/services/shelf_recognition_engine na Macu Apple Silicon. Użytkownik chce uniknąć aktualizacji przez ZIP. Zachowuj istniejące zmiany, interfejs CLI i oba silniki.
- Powiązany projekt Flutter to /Users/bp/services/shelf_recognition_app. Zmiany w nim lub w Sales Companion wykonuj tylko w ramach odpowiedniego zadania. Użytkownik pracuje też z Symfony, MariaDB i React.
- Analiza zdjęć ma działać lokalnie po pobraniu wag i zależności. Nie wysyłaj zdjęć do zewnętrznych usług. Prezentuj rzeczywiste detekcje i pomiary. Nie wymyślaj SKU, cen, pewności ani wyników testów.
- Przed użyciem komercyjnym osobno weryfikuj licencje kodu, wag, danych i możliwość wykorzystania adnotacji. ShelfSet jest na razie wariantem testowym. Sama licencja repozytorium nie rozstrzyga tych kwestii.

## Co już działa w Pythonie

- Przeczytaj README.md, detect.py, shelfset.py, run.sh, requirements.txt i test_detect.py. Python 3.11, lokalne .venv. Przy przekazaniu wszystkie 7 testów przeszło. Uruchomienie testów w katalogu projektu to .venv/bin/python -m unittest -v.
- RT-DETR-R18 to jedyny wariant RT-DETR, PekingU/rtdetr_r18vd przez PyTorch i Transformers. Model bazowy COCO wykrywa klasy ogólne. Nie był jeszcze dotrenowany do wszystkich opakowań.
- ShelfSet korzysta z lokalnego eksportu shelf_android.tflite również używanego w wariancie testowym Fluttera. Próg 0,25. Wejście RGB 1280 × 1280 z zachowaniem proporcji i dopełnieniem, wynik [1,300,6]. Sprawdź weights() w shelfset.py. Na tym Macu działało przez bibliotekę TensorFlow Lite C z tflite_flutter 0.12.1. Alternatywa ai-edge-litert nie była tu testowana.
- Wyniki to JPG z ramkami oraz JSON z metadanymi i detections (label, score, xyxy w pikselach po korekcie EXIF). Domyślne katalogi results/ i results/shelfset/. Przy porównaniach wskazuj oddzielne nowe --out, żeby nie nadpisać wyników. --tile włącza analizę nakładających się fragmentów. Sprawdzaj duplikaty oraz pominięcia na granicach.

## Odtworzenie eksperymentu

```bash
bash run.sh "$HOME/Downloads/shelf_1.jpeg" --engine rtdetr18 --offline --out results/check_rt
bash run.sh "$HOME/Downloads/shelf_1.jpeg" --engine shelfset --offline --out results/check_ss
bash run.sh "$HOME/Downloads/shelf_1.jpeg" --engine shelfset --offline --tile 800 --out results/check_ss800
```

W poprzednim teście na tym zdjęciu 922 × 2048 px RT-DETR dał 26 ramek (25 bottle i 1 refrigerator), ShelfSet 48 ramek product, ShelfSet z --tile 800 po odrzuceniu uciętych ramek 50. W bieżącym projekcie potwierdzono zapisany wynik ShelfSet 48. Pozostałe wartości pochodzą z wcześniejszych uruchomień. Liczba ramek nie mierzy jakości. Brakuje ręcznie sprawdzonego wzorca. Score detekcji nie oznacza pewności SKU.

## Kierunek rozwoju omawiany z użytkownikiem

1. Proponowany kolejny etap to lokalny panel WWW do porównania obu detektorów na tym samym zdjęciu. Dwa podglądy, powiększenie, progi, fragmenty, liczba ramek, czasy i JSON. Zachować CLI i wspólną logikę detekcji. Panel nie jest jeszcze wdrożony.
2. Przygotować dane dla RT-DETR. ShelfSet może proponować ramki klasy product na własnych zdjęciach. Człowiek uzupełnia pominięcia, poprawia obrysy i usuwa błędne wskazania. Eksport COCO [x,y,width,height] wymaga konwersji z xyxy. Zachować źródło i status weryfikacji. Oddzielić sklepy i sesje między treningiem, walidacją i niezależnym testem. Mierzyć precision, recall, mAP, błąd liczby facingów oraz czas analizy.
3. Dotrenować detektor na sprawdzonych danych. Oddzielić wykrywanie frontów opakowań od identyfikacji SKU. Przetestować embeddingi DINOv2 Small i MobileNetV3 na wycinkach oraz podobieństwo kosinusowe do katalogu wzorców. Niepewne produkty oznaczać jako nieznane. Wersjonować model, preprocessing i zgodne z nimi wektory.
4. Późniejsze etapy to OCR cenówek, wiązanie cen z grupami produktów i półkami, analiza ekspozycji oraz integracja z Sales Companion. Docelowo wyniki pomagają wypełniać formularze wizyt.
5. Cel mobilny to offline Android i iOS, najpierw Android. Wzorzec efektu https://www.youtube.com/watch?v=3SAZFpKOfb0&t=19s (szczególnie 0:43–0:48). Stabilne zielone ramki nad podglądem, okresowa detekcja, płynne śledzenie między klatkami, kompensacja opóźnienia i ruchu aparatu, kontrola kąta i odległości. W przyszłości nazwa SKU i cena przy produkcie. Film nie potwierdza konkretnego algorytmu. Sprawdź aktualny kod Fluttera przed oceną, które funkcje są już gotowe.
