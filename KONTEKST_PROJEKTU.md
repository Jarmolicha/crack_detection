# Kontekst projektu (dla każdego, kto przejmuje pracę, także z asystentem AI)

Ten plik uzupełnia README.md: opisuje, **co już zrobiono, co sprawdzono, jakie błędy znaleziono i co zostało**.
Jeśli pracujesz z asystentem AI, każ mu go przeczytać na początku.

## O co chodzi

Projekt zaliczeniowy (wymagania w `task.txt`): segmentacja pęknięć nawierzchni.
Trenujemy 3 architektury (Unet, FPN, DeepLabV3+) na 2 zbiorach (DeepCrack, UAV-CrackX) = **6 eksperymentów**.
Teza do sprawdzenia: jakość i charakterystyka danych ważą więcej niż wybór architektury.

- **Config 1** (`configs/base_subset.yaml`): DeepCrack **zawężony**. **Config 2** (`configs/config2.yaml`): UAV-CrackX.
- **Zawężenie DeepCrack (decyzja o czasie, do opisania w prezentacji):** pełny DeepCrack ma 8414 obrazów treningowych i trenuje się
  na GTX 1060 kilka godzin na model. `task.txt` dopuszcza użycie części zbioru z uzasadnieniem, więc `base_subset.yaml` używa
  **280 train / 60 val** (losowo, seed 42, `make_subset.py`, manifest `manifests/manifest_deepcrack_subset.csv`) i **pełnego testu (1096)**.
  Liczba 280 jest taka sama jak w UAV-CrackX, więc różnica między zbiorami wynika ze źródła danych, a nie z ich ilości.
  Oryginalny `configs/base.yaml` (pełny DeepCrack) zostaje w repo, ale **nie jest używany do porównania**: wyniki z niego
  (np. pełny Unet od koleżanki) nie są porównywalne z resztą i nie wolno ich mieszać z tabelą.
  Koszt: DeepCrack przy 280 obrazach prawdopodobnie osiąga niższe metryki niż przy pełnym zbiorze. Jest to ograniczenie do wymienienia.
- Jedyna różnica między configami to zbiór danych. Seed 42, batch 8, crop 384, lr 3e-4, resnet34, max 30 epok,
  early stopping (patience 7) na `val/dice` są **wspólne i nie wolno ich zmieniać** (wymaganie: te same warunki dla wszystkich).
  Jeśli komuś brakuje pamięci GPU i musi zmniejszyć `batch_size`, musi to zrobić **cała grupa** dla wszystkich 6 runów.

## Stan prac (stan na 2026-11-29)

| Zbiór | Unet | FPN | DeepLabV3+ |
|---|---|---|---|
| config2 (UAV-CrackX) | gotowe | gotowe | gotowe |
| base_subset (DeepCrack, 280 train) | gotowe | gotowe | gotowe |

**Wszystkie 6 eksperymentów + ocena krzyżowa + prezentacja są gotowe** (`prezentacja/Crack_detection_dane_czy_architektura.pptx`).

(Koleżanka z grupy puszczała pełny `base.yaml` + Unet. Ten wynik NIE jest porównywalny z zawężonym DeepCrack, patrz wyżej.)

Zaktualizuj tę tabelę, gdy ktoś coś skończy.

Wyniki gotowych runów (zbiór testowy własnego zbioru, jeden seed):

| Zbiór / model | test/dice | test/iou | najlepszy val/dice (epoka) | czas treningu |
|---|---|---|---|---|
| UAV-CrackX / Unet | 0.743 | 0.600 | 0.760 (16) | 10,1 min (24 epoki) |
| UAV-CrackX / FPN | 0.728 | 0.583 | 0.751 (21) | 7,0 min (29 epok) |
| UAV-CrackX / DeepLabV3+ | 0.705 | 0.559 | 0.733 (12) | 6,4 min (20 epok) |
| DeepCrack (280) / Unet | 0.522 | 0.402 | 0.573 (8) | 8,3 min (16 epok) |
| DeepCrack (280) / FPN | 0.508 | 0.402 | 0.570 (6) | 3,4 min (14 epok) |
| DeepCrack (280) / DeepLabV3+ | 0.472 | 0.368 | 0.536 (7) | 4,8 min (15 epok) |

Ocena krzyżowa (`results/cross_eval.csv`, test/dice; „A → B” = trening na A, test na B):

| Architektura | DeepCrack → DeepCrack | DeepCrack → UAV | UAV → UAV | UAV → DeepCrack |
|---|---|---|---|---|
| Unet | 0.522 | 0.235 | 0.743 | 0.413 |
| FPN | 0.508 | 0.040 | 0.728 | 0.389 |
| DeepLabV3+ | 0.472 | 0.104 | 0.705 | 0.408 |

Wniosek: sieci różnią się o ≤ 0.05 dice w obrębie jednego zbioru, a zmiana zbioru zabiera 42-92% wyniku (UAV → DeepCrack zachowuje
53-58%, DeepCrack → UAV 8-45%). Teza częściowo potwierdzona; hipoteza „DeepCrack da wysokie metryki na własnym teście” nie (0.47-0.52).
Uwaga: 143 z 1096 obrazów testowych DeepCrack nie ma pęknięć (pusta predykcja liczona jako dice 1.0), co lekko zawyża wyniki na DeepCrack.

Sprzęt autora tych runów: GTX 1060 3 GB, Python 3.11, torch 2.5.1+cu121. Czasy na innym sprzęcie będą inne.

## Jak ustawić środowisko i dane

1. `py -3.11 -m venv .venv`, potem `torch`/`torchvision` z `https://download.pytorch.org/whl/cu121`, potem
   `pip install lightning segmentation-models-pytorch albumentations mlflow opencv-python pandas numpy rasterio matplotlib`.
   (Python 3.13 jest zbyt nowy dla torch z CUDA, użyj 3.11 lub 3.12.)
2. Dane nie są w gicie (`data/` w `.gitignore`). Układ folderów musi pasować do manifestów w `manifests/`:
   - `data/raw/deepcrack/{train_img,train_lab,test_img,test_lab}/`: z `https://data.lib.vt.edu/articles/dataset/Concrete_Crack_Conglomerate_Dataset/16625056`
     (zip ma foldery `Train/images`, `Train/masks`, `Test/images`, `Test/masks`, trzeba je przenazwać). 9899 train + 1096 test.
   - `data/raw/uavcrackx/{images,masks}/`: z repo `SHAN-JH/UAV-CrackX-Datasets`, **tylko skala X16**
     (`leftImg8bit/{train,val}/UAV-CrackX16/*` do `images/`, `gtFine/train/UAV-CrackX16/*` do `masks/`). 500 zdjęć, 400 masek.
3. **Nie generuj manifestów od nowa**, są w repo (seed 42, wspólny podział). Podział: DeepCrack 8414/1485/1096 (train/val/test),
   UAV-CrackX 280/60/60 (val i test wycięte losowo z 400 par z maskami, bo oficjalny val nie ma masek).

## Jak puścić swoją kombinację i oddać wyniki

```powershell
$env:PYTHONPATH='src'
.venv\Scripts\python -m crackseg.train configs/config2.yaml --arch DeepLabV3+     # config jest argumentem pozycyjnym, bez --config
.venv\Scripts\python -m crackseg.export_results                                    # metryki z mlflow.db -> results/<zbiór>_<arch>.json
.venv\Scripts\python -m crackseg.predict_figures configs/config2.yaml --ckpt <best_ckpt z json>   # obrazki + dice per obraz
.venv\Scripts\python -m crackseg.summarize_results                                 # tabela + wykres ze wszystkich json
.venv\Scripts\python -m crackseg.cross_eval                                        # każdy model na teście obu zbiorów -> results/cross_eval.csv
.venv\Scripts\python -m crackseg.compare_models --trained-on uavcrackx --tested-on uavcrackx --n 4 --compact   # 3 sieci na tych samych obrazach
```

Pozostałe: `crackseg.make_subset` (tworzy `manifest_deepcrack_subset.csv`, już w repo). Zmiana configu na `base_subset.yaml` dotyczy
tylko DeepCrack; config2 działa bez zmian.

Do gita idzie **tylko `results/`** (JSON, CSV, PNG) i zmiany w kodzie. `outputs/`, `logs/`, `mlflow.db`, `mlruns/`, `*.ckpt` zostają lokalnie.
Checkpointy (ok. 100 MB) wymieniamy poza gitem, np. przez wspólny dysk. Pracujemy na branchu `feature/results-and-fixes`.

## Błędy znalezione po drodze (już naprawione w `src/crackseg/model.py`)

0. **Dice = NaN dla obrazów bez pęknięcia.** Ok. 14% obrazów DeepCrack ma pustą maskę (UAV-CrackX: żadnego). Dla pustej maski i pustej
   predykcji dice z smp to 0/0 = NaN, co zatruwa średnią z epoki, a early stopping kończy trening po 1. epoce. Poprawka w `_shared_eval`:
   dice/IoU liczone ręcznie, puste/puste = 1.0. Wyniki UAV-CrackX się nie zmieniły (tam nie ma pustych masek). Pełny `base.yaml` na DeepCrack
   (jeśli ktoś go puścił przed poprawką) mógł się po cichu przerwać po jednej epoce.

1. **`DeepLabV3+` nie istnieje w smp.** `smp.create_model("DeepLabV3+")` rzuca `KeyError`, poprawna nazwa to `DeepLabV3Plus`.
   Dodano alias w `CrackSegModel.__init__`. Bez tego `--run-all` wywala się na każdym DeepLabie, a `main()` łapie wyjątek
   i tylko wpisuje `FAILED`, więc łatwo to przeoczyć.
2. **Walidacja/test na pełnych obrazach wymaga boków podzielnych przez 32.** UAV-CrackX ma obrazy 378x672. Unet w smp to toleruje
   (`requires_divisible_input_shape = False`), ale FPN i DeepLabV3+ rzucają `RuntimeError` w pierwszej walidacji.
   Poprawka: `forward` dopełnia wejście (reflect) do wielokrotności 32 i przycina wynik. Dotyczy to **wszystkich** architektur
   dla uczciwego porównania. Trening (crop 384) i DeepCrack (448x448) nie są dotknięte. Run Unet na config2 wykonano po poprawce.
3. README miało `--config configs/...`, a `train.py` przyjmuje config pozycyjnie. Poprawione.
4. `run_name` w configach zawiera "unet" niezależnie od architektury. To tylko etykieta w MLflow, prawdziwa architektura jest
   w parametrze `arch` i w nazwie pliku w `results/`. Skrypty eksportu opierają się na parametrach, nie na nazwie.

## Co sprawdzono (żeby nie powtarzać)

- Próbny trening DeepLabV3+ na DeepCrack (batch 8, crop 384, 30 kroków): mieści się w 3 GB VRAM (szczyt 2784 MiB), ok. 2 it/s.
- Pełne runy config2 Unet i FPN przeszły (fit + test na najlepszym checkpoincie).
- Średni dice z `predict_figures.py` liczony obraz po obrazie zgadza się z `test/dice` z treningu (0.7435 i 0.7283),
  więc ocena offline jest spójna z oceną w treningu.
- Wszystkie ścieżki z obu manifestów istnieją na dysku (10995 + 400 par).

## Czego jeszcze brakuje (ważne przed prezentacją)

0. **(Rozwiązane, patrz tabela oceny krzyżowej wyżej i `cross_eval.py`)** Punkt 1 poniżej opisuje stan sprzed oceny krzyżowej.
1. **Teza nie była sprawdzona tym, co mieliśmy.** README twierdzi, że model z DeepCrack słabo generalizuje na dane z drona.
   Ale każdy model jest teraz oceniany **tylko na teście własnego zbioru**, więc tego nie widać. Potrzebna jest ocena krzyżowa:
   modele z DeepCrack na teście UAV-CrackX i odwrotnie. `predict_figures.py` to potrafi (podaj config drugiego zbioru), ale
   **użyj `--out results/cross`**, inaczej nadpisze pliki `results/per_image/<zbiór>_<arch>.csv` modelu trenowanego na tym zbiorze.
   Do tego służy `python -m crackseg.cross_eval` (wszystkie modele na teście obu zbiorów -> `results/cross_eval.csv`,
   obrazki w `results/cross/figures/`). Uruchom po treningach i `export_results`; wymaga checkpointów lokalnie.
2. **Teza „przed treningami”** (wymaganie z `task.txt`) jest w README, ale bez daty. Warto to wyraźnie oznaczyć.
3. **Sekcja „co nie zadziałało i dlaczego”** do prezentacji: zalążek to punkty 1-2 z listy błędów wyżej.
4. **Wiarygodność wniosków:** jeden seed, test UAV-CrackX to tylko 60 obrazów. Różnica Unet vs FPN (ok. 0.015 dice) jest mała
   i nie wystarcza do orzekania, która architektura jest lepsza.
5. Wspólny zestaw „trudnych” obrazów do porównania modeli: weź id z `results/per_image/*.csv` (najniższy dice u wszystkich modeli)
   i narysuj je dla każdego modelu przez `predict_figures.py --ids <id> ...`.
6. Nie ma jeszcze testów automatycznych. Sprawdzenia powyżej były ręczne.

## Pułapki

- Obrazki w `results/figures/` powstają z konkretnego checkpointu, a pole `best_ckpt` w JSON jest ścieżką lokalną autora.
- `export_results.py` bierze ostatni **zakończony** run dla pary (zbiór, architektura). Przerwany trening nie trafi do `results/`.
- Eksperyment MLflow `smoke` to próbne uruchomienia, nie są wynikami.
- Nie rób `git add .`, bo w folderze są `.venv/`, `data/` itp. (są w `.gitignore`, ale lepiej dodawać pliki jawnie).
