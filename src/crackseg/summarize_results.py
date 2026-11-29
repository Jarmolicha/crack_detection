"""Zbiera wszystkie results/*.json w jedną tabelę (results/summary.csv) i wykres (results/summary.png).

Uruchomienie z głównego folderu projektu (po tym, jak wszyscy wrzucili swoje results/*.json):
    $env:PYTHONPATH='src'
    python -m crackseg.summarize_results

Wykres pokazuje test/dice dla każdej kombinacji zbiór x architektura. Brakujące kombinacje
(nie wszyscy jeszcze skończyli) są po prostu pominięte, a skrypt wypisuje, czego brakuje.
Uwaga: każdy model jest oceniany na teście SWOJEGO zbioru, więc słupki z różnych zbiorów
nie mówią nic o generalizacji między zbiorami (patrz KONTEKST_PROJEKTU.md).
"""
import argparse
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ARCHS = ["Unet", "FPN", "DeepLabV3+"]
DATASETS = ["deepcrack_subset", "uavcrackx"]          # deepcrack_subset = DeepCrack zawężony do 280/60/1096 (patrz make_subset.py)
LABELS = {"deepcrack_subset": "DeepCrack (280 train)", "uavcrackx": "UAV-CrackX (280 train)"}
COLUMNS = ["dataset", "arch", "test_dice", "test_iou", "best_val_dice", "best_val_epoch",
           "epochs_run", "train_minutes", "batch_size", "crop", "lr"]


def load(results_dir: Path) -> pd.DataFrame:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(results_dir.glob("*.json"))]
    if not rows:
        raise SystemExit(f"Brak plików *.json w {results_dir} - najpierw uruchom crackseg.export_results.")
    df = pd.DataFrame(rows)
    extra = sorted(set(df["dataset"]) - set(DATASETS))      # np. pełny "deepcrack" od kogoś z grupy: zostaje w tabeli
    df["dataset"] = pd.Categorical(df["dataset"], DATASETS + extra, ordered=True)
    df["arch"] = pd.Categorical(df["arch"], ARCHS, ordered=True)
    return df.sort_values(["dataset", "arch"])[[c for c in COLUMNS if c in df.columns]].reset_index(drop=True)


def check_missing_and_mismatch(df: pd.DataFrame) -> None:
    have = set(zip(df["dataset"].astype(str), df["arch"].astype(str)))
    missing = [f"{d}/{a}" for d in DATASETS for a in ARCHS if (d, a) not in have]
    if missing:
        logger.warning("Brakuje kombinacji: %s", ", ".join(missing))
    # wymaganie z task.txt: te same hiperparametry dla wszystkich -> ostrzeż, jeśli ktoś miał inne
    for col in ("batch_size", "crop", "lr"):
        if col in df and df[col].nunique() > 1:
            logger.warning("UWAGA: kolumna %s ma różne wartości %s - porównanie nie jest uczciwe.",
                           col, sorted(df[col].dropna().unique().tolist()))


def plot(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.25
    x = np.arange(len(DATASETS))
    for i, arch in enumerate(ARCHS):
        vals = []
        for d in DATASETS:
            sel = df[(df["dataset"] == d) & (df["arch"] == arch)]
            vals.append(sel["test_dice"].iloc[0] if len(sel) else np.nan)
        bars = ax.bar(x + (i - 1) * width, vals, width, label=arch)
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[d] for d in DATASETS])
    ax.set_ylabel("test/dice")
    ax.set_ylim(0, 1)
    ax.set_title("Test/dice: architektura x zbiór (każdy model na teście własnego zbioru)", fontsize=10)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Tabela i wykres porównawczy z results/*.json")
    parser.add_argument("--dir", default="results")
    args = parser.parse_args()

    out = Path(args.dir)
    df = load(out)
    check_missing_and_mismatch(df)
    df.round(4).to_csv(out / "summary.csv", index=False)
    plot(df, out / "summary.png")
    print(df.drop(columns=["lr"], errors="ignore").round(3).to_string(index=False))
    logger.info("zapisano %s i %s", out / "summary.csv", out / "summary.png")


if __name__ == "__main__":
    main()
