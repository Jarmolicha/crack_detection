"""Ocena krzyżowa: każdy model oceniany na teście OBU zbiorów (własnym i obcym).

To jest właściwy test tezy projektu (jakość/charakter danych > architektura):
model z DeepCrack na teście UAV-CrackX i model z UAV-CrackX na teście DeepCrack.

Uruchomienie z głównego folderu projektu, po treningach i crackseg.export_results:
    $env:PYTHONPATH='src'
    python -m crackseg.cross_eval

Wyniki: results/cross_eval.csv, results/cross/per_image/*.csv, results/cross/figures/*.png (najgorsze przykłady).
Checkpointy bierze z pola best_ckpt w results/*.json (ścieżki lokalne autora treningu!).
"""
import argparse
import json
import logging
from pathlib import Path

import pandas as pd
import torch
import yaml

from crackseg.data import CrackDataset
from crackseg.model import CrackSegModel
from crackseg.predict_figures import draw, evaluate, predict_one

logger = logging.getLogger(__name__)

CONFIGS = {"deepcrack_subset": "configs/base_subset.yaml", "uavcrackx": "configs/config2.yaml"}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Ocena krzyżowa modeli na obu zbiorach")
    parser.add_argument("--results", default="results")
    parser.add_argument("--n", type=int, default=6, help="ile najgorszych obrazów narysować dla zbioru obcego")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = Path(args.results)
    datasets = {}
    for name, cfg_path in CONFIGS.items():
        d = yaml.safe_load(open(cfg_path, encoding="utf-8"))["data"]
        datasets[name] = CrackDataset(d["manifest"], d["data_dir"], "test")      # bez augmentacji

    rows = []
    for jp in sorted(res.glob("*.json")):
        info = json.loads(jp.read_text(encoding="utf-8"))
        if info["dataset"] not in CONFIGS:
            logger.warning("pomijam %s (zbiór %s poza oceną krzyżową)", jp.name, info["dataset"])
            continue
        ckpt = info.get("best_ckpt")
        if not ckpt or not Path(ckpt).exists():
            logger.warning("pomijam %s: brak checkpointu lokalnie (%s)", jp.name, ckpt)
            continue
        model = CrackSegModel.load_from_checkpoint(ckpt, map_location=device).to(device).eval()
        for tested_on, ds in datasets.items():
            df = evaluate(model, ds, device)
            tag = f"{info['dataset']}_{info['arch'].replace('+', 'Plus')}_on_{tested_on}"
            (res / "cross" / "per_image").mkdir(parents=True, exist_ok=True)
            df[["id", "dice", "iou"]].to_csv(res / "cross" / "per_image" / f"{tag}.csv", index=False)
            rows.append({"trained_on": info["dataset"], "arch": info["arch"], "tested_on": tested_on,
                         "test_dice": df["dice"].mean(), "test_iou": df["iou"].mean(), "n_images": len(df)})
            logger.info("%s -> %s: dice=%.4f iou=%.4f", f"{info['dataset']}/{info['arch']}", tested_on,
                        rows[-1]["test_dice"], rows[-1]["test_iou"])
            if tested_on != info["dataset"]:                       # obrazki tylko dla zbioru obcego
                worst = [predict_one(model, ds, i, device) for i in df.sort_values("dice").head(args.n)["idx"]]
                draw(worst, f"{info['arch']} trenowany na {info['dataset']}, test na {tested_on}",
                     res / "cross" / "figures" / f"{tag}_worst.png")

    out = pd.DataFrame(rows)
    if out.empty:
        raise SystemExit("Brak modeli do oceny - najpierw treningi i crackseg.export_results.")
    out.round(4).to_csv(res / "cross_eval.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
