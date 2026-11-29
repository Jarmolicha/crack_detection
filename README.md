# Crack Detection — Segmentacja pęknięć na nawierzchniach

> **Przejmujesz pracę albo pracujesz z asystentem AI?** Najpierw przeczytaj [KONTEKST_PROJEKTU.md](KONTEKST_PROJEKTU.md):
> stan prac, znalezione błędy, to, co już sprawdzono, i to, czego jeszcze brakuje.

## Cel projektu

Celem projektu jest zbadanie, czy **jakość i charakterystyka danych treningowych mają większe znaczenie niż wybór architektury sieci neuronowej** w zadaniu segmentacji pęknięć na nawierzchniach drogowych i betonowych.

Główną tezą jest: model wytrenowany na „idealnych” zdjęciach z bliska (DeepCrack) może osiągnąć wysokie metryki w teście, ale słabo allgemejuje na realne dane z drona. Model wytrenowany na zdjęciach z UAV (UAV-CrackX) może mieć niższe metryki w „czystym” teście, ale będzie bardziej przydatny w praktyce.

## Wymagania z task.txt

1. Wytrenować **3 architektury** na uszkodzeniach (Unet, FPN, DeepLabV3+)
2. Podawać źródło danych (DeepCrack + UAV-CrackX)
3. **2 eksperymenty na każdą architekturę** (łącznie 6: 3 architektury × 2 zbiory danych)
4. Porównać modele
5. Konfiguracja 1 (wspólna): te same warunki dla wszystkich — seed, hiperparametry, augmentacja, podział danych
6. Konfiguracja 2 (jedna zmiana): inny **zbiór danych** (zmiana źródła)
7. Teza przed treningami
8. Można użyć części zbioru (z uzasadnieniem)
9. Prezentacja: problem, zbiór, metoda, źródło, opis, architektury, konfiguracja, zmiany
10. Porównanie: obraz, maska, predykcja — przykłady gdzie modele się mylą
11. Która konfiguracja najlepsza
12. Co nie zadziałało i dlaczego

## Struktura repozytorium

```
crack_detection/
├── task.txt                  # wymagania projektu
├── README.md                 # ten plik
├── pyproject.toml            # zależności Pythona
├── .gitignore                # pliki wykluczone z gita (data/, outputs/, logs/ itp.)
├── configs/
│   ├── base.yaml             # Config 1: trening na DeepCrack (zdjęcia z bliska)
│   └── config2.yaml          # Config 2: trening na UAV-CrackX (zdjęcia z drona)
├── data/
│   └── raw/
│       ├── deepcrack/        # Dane: Conglomerate Concrete Crack Detection (DeepCrack)
│       └── uavcrackx/        # Dane: UAV-CrackX (skala X16)
├── manifests/
│   ├── manifest_deepcrack.csv   # wygenerowany manifest dla DeepCrack
│   └── manifest_uavcrackx.csv   # wygenerowany manifest dla UAV-CrackX
├── src/
│   └── crackseg/
│       ├── create_manifest.py   # skrypt generujący manifests/*.csv
│       ├── data.py              # CrackDataset — ładowanie par obraz+maska
│       ├── datamodule.py        # CrackDataModule — PyTorch Lightning DataModule
│       ├── model.py             # CrackSegModel — Unet / FPN / DeepLabV3+
│       ├── transform.py         # augmentacje albumentations
│       ├── train.py             # główny skrypt treningowy
│       └── logging_utils.py     # konfiguracja logowania
└── outputs/                  # checkpointy i logi z treningów (tworzone automatycznie)
├── logs/                     # pliki .log z każdego uruchomienia
└── mlflow.db                 # baza MLFlow (tworzona automatycznie)
```

## Pochodzenie danych

| Zbiór | Źródło | Opis | Liczba par (obraz + maska) |
|-------|--------|------|---------------------------|
| **DeepCrack** | `https://data.lib.vt.edu/articles/dataset/Concrete_Crack_Conglomerate_Dataset/16625056` | Zdjęcia pęknięć z bliska, wysoka rozdzielczość, idealnie wycinkowane pęknięcia. Podział na Train/Test. | 9899 train + 1096 test |
| **UAV-CrackX** | `https://github.com/SHAN-JH/UAV-CrackX-Datasets/tree/master/UAV-CrackX` | Zdjęcia z UAV/drona, skala X16 (najwyższa dostępna rozdzielczość w tym zbiorze). Struktura leftImg8bit + gtFine. | 400 par (maska istnieje tylko dla train, nie ma gtFine/val) |

## Trzy architektury

Wszystkie obsługiwane przez `segmentation_models_pytorch` (`smp.create_model`), enkoder `resnet34`, strata Dice + BCE:

| Model | Zastosowanie |
|-------|-------------|
| **Unet** | Klasyczny enkoder-dekoder z skip connection, dobra baza porównawcza, szybki trening |
| **FPN** | Feature Pyramid Network, lepiej radzi sobie z obiektami w różnych skalach (cienkie i grube pęknięcia) |
| **DeepLabV3+** | Atrous convolution, szersze pole widzenia, lepiej odróżnia pęknięcie od cienia/brudu |

## Dwie konfiguracje

| | Config 1 (`configs/base.yaml`) | Config 2 (`configs/config2.yaml`) |
|---|---|---|
| **Zbiór danych** | DeepCrack (zdjęcia z bliska) | UAV-CrackX (zdjęcia z drona) |
| **Zmiana** | — | Inne źródło danych (nie rozdzielczość!) |
| **Manifest** | `manifests/manifest_deepcrack.csv` | `manifests/manifest_uavcrackx.csv` |
| **Hipoteza** | Wysokie metryki na teście, słaba generalizacja na dane z drona | Niższe metryki w „czystym” teście, lepsza generalizacja w warunkach rzeczywistych |

Wspólne parametry: `seed: 42`, `batch_size: 8`, `crop: 384`, `max_epochs: 30`, `lr: 3.0e-4`, `encoder: resnet34`, early stopping na `val/dice` (patience 7).

## Jak uruchomić trening

### Wymagania wstępne
```powershell
pip install lightning segmentation-models-pytorch albumentations mlflow opencv-python pandas numpy rasterio
```

### Generowanie manifestów (raz)
```powershell
$env:PYTHONPATH='src'
python -m crackseg.create_manifest
```

### Pojedynczy trening

**Config 1 — DeepCrack (zdjęcia z bliska):**
```powershell
$env:PYTHONPATH='src'
python -m crackseg.train configs/base.yaml --arch Unet
python -m crackseg.train configs/base.yaml --arch FPN
python -m crackseg.train configs/base.yaml --arch DeepLabV3+
```

**Config 2 — UAV-CrackX (zdjęcia z drona):**
```powershell
$env:PYTHONPATH='src'
python -m crackseg.train configs/config2.yaml --arch Unet
python -m crackseg.train configs/config2.yaml --arch FPN
python -m crackseg.train configs/config2.yaml --arch DeepLabV3+
```

### Wszystkie 6 eksperymentów naraz
```powershell
python -m crackseg.train --run-all
```

## Wyniki: jak je zebrać i wrzucić na repo

`outputs/`, `logs/`, `mlflow.db` i `*.ckpt` są w `.gitignore`, więc same nie trafią na repo. Po swoim treningu (z głównego folderu projektu):

```powershell
$env:PYTHONPATH='src'
# 1. metryki z MLflow -> results/<zbiór>_<arch>.json (małe pliki, do commita)
python -m crackseg.export_results
# 2. najgorsze przykłady: obraz | maska | predykcja -> results/figures/, dice per obraz -> results/per_image/
python -m crackseg.predict_figures configs/base.yaml --ckpt <ścieżka z pola best_ckpt w results/*.json>
```

```powershell
# 3. gdy są wyniki od wszystkich: tabela + wykres porównawczy -> results/summary.csv, results/summary.png
python -m crackseg.summarize_results
```

Do gita dodajemy tylko `results/` (JSON, CSV, PNG). Checkpointy `.ckpt` (ok. 100 MB) wymieniamy poza gitem, np. przez wspólny dysk.
Każda kombinacja zbiór × architektura ma osobne pliki, więc przy pushach od kilku osób nie ma konfliktów.
Uwaga: `run_name` w configach zawiera "unet", ale to tylko etykieta w MLflow. Faktyczna architektura jest w parametrze `arch` i w nazwie pliku w `results/`.

## Co zapisać do prezentacji (po swoim treningu)

1. Konfiguracja (Config 1 DeepCrack / Config 2 UAV-CrackX)
2. Architektura (Unet / FPN / DeepLabV3+)
3. Najlepszy `val/dice` (z logów lub MLFlow)
4. `test/dice` i `test/iou` (na końcu treningu)
5. Czy trening się powiódł
6. Zrzut ekranu z predykcją (obraz + maska prawdziwa + predykcja modelu) z najlepszego checkpointu w `outputs/`

## Hipoteza końcowa

**Jakość i charakterystyka danych treningowych są ważniejsze niż wybór architektury sieci.** Bez reprezentatywnych danych (skala, kontekst z drona) nawet najlepsza sieć będzie bezwartościowa w praktyce.

## Uwagi techniczne

- UAV-CrackX nie posiada masek dla walidacji (`gtFine/val/` nie istnieje w źródle), więc 100 zdjęć z walidacji zostało skopiowanych do `images/` ale nie trafia do manifestu (brak pary z maską). Do treningu trafiają tylko 400 par obraz+maska.
- Stary plik `manifests/manifest.csv` (deep_crack ze starego formatu) został zachowany, ale nie jest używany przez nowe konfiguracje.
- Wszystkie pliki w `data/` są na `.gitignore` i nie trafiają do repozytorium git.