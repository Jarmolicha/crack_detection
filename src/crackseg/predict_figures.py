"""Obrazki do prezentacji: obraz | maska prawdziwa | predykcja, dla przykładów, w których model się myli.

Uruchomienie z głównego folderu projektu:
    $env:PYTHONPATH='src'
    python -m crackseg.predict_figures configs/config2.yaml --ckpt outputs/2/<run_id>/checkpoints/<plik>.ckpt

Ścieżkę do checkpointu zapisuje też results/<zbiór>_<arch>.json (pole best_ckpt).

Co robi:
  1. liczy dice i IoU dla każdego obrazu ze zbioru testowego -> results/per_image/<zbiór>_<arch>.csv
     (te pliki pozwalają porównać modele na TYCH SAMYCH obrazach bez ponownego uruchamiania sieci),
  2. rysuje N najgorszych obrazów (domyślnie 6) -> results/figures/<zbiór>_<arch>_worst.png,
  3. opcjonalnie rysuje wskazane obrazy (--ids), żeby pokazać ten sam przykład dla każdego modelu.
"""
import argparse
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                                   # bez okna, tylko zapis do pliku
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from crackseg.data import CrackDataset
from crackseg.model import CrackSegModel

logger = logging.getLogger(__name__)

MEAN = np.array([0.485, 0.456, 0.406])                  # statystyki ImageNet z albumentations.Normalize
STD = np.array([0.229, 0.224, 0.225])


def denormalize(img: torch.Tensor) -> np.ndarray:
    '''(3,H,W) znormalizowany tensor -> (H,W,3) uint8 do wyświetlenia'''
    x = img.permute(1, 2, 0).numpy() * STD + MEAN
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def dice_iou(pred: torch.Tensor, gt: torch.Tensor) -> tuple[float, float]:
    '''dice i IoU dla jednego obrazu; obraz bez pęknięcia i bez predykcji -> 1.0'''
    tp = (pred * gt).sum().item()
    fp = (pred * (1 - gt)).sum().item()
    fn = ((1 - pred) * gt).sum().item()
    denom_d, denom_i = 2 * tp + fp + fn, tp + fp + fn
    return (2 * tp / denom_d if denom_d else 1.0), (tp / denom_i if denom_i else 1.0)


@torch.no_grad()
def predict_one(model: CrackSegModel, ds: CrackDataset, i: int, device: str) -> dict:
    img, gt = ds[i]
    logits = model(img.unsqueeze(0).to(device))
    pred = (logits.sigmoid() > 0.5).float().cpu()[0]
    dice, iou = dice_iou(pred, gt)
    return {"idx": i, "id": ds.split_samples_df.loc[i, "id"], "dice": dice, "iou": iou,
            "_img": img, "_gt": gt[0].numpy(), "_pred": pred[0].numpy()}


def evaluate(model: CrackSegModel, ds: CrackDataset, device: str) -> pd.DataFrame:
    '''dice i IoU dla każdego obrazu; NIE trzyma obrazów w pamięci (DeepCrack test ma 1096 x 448x448)'''
    rows = []
    for i in range(len(ds)):
        r = predict_one(model, ds, i, device)
        rows.append({k: v for k, v in r.items() if not k.startswith("_")})
    return pd.DataFrame(rows)


def draw(rows: list[dict], title: str, path: Path) -> None:
    fig, axes = plt.subplots(len(rows), 3, figsize=(10, 3.2 * len(rows)), squeeze=False)
    for ax_row, r in zip(axes, rows):
        ax_row[0].imshow(denormalize(r["_img"]))
        ax_row[1].imshow(r["_gt"], cmap="gray", vmin=0, vmax=1)
        ax_row[2].imshow(r["_pred"], cmap="gray", vmin=0, vmax=1)
        ax_row[0].set_ylabel(f"{r['id']}\ndice={r['dice']:.2f}", fontsize=8)
        for ax in ax_row:
            ax.set_xticks([]); ax.set_yticks([])
    for ax, name in zip(axes[0], ["obraz", "maska (prawda)", "predykcja"]):
        ax.set_title(name)
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    logger.info("zapisano %s", path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Predykcje do prezentacji (najgorsze przykłady)")
    parser.add_argument("config", help="configs/base.yaml albo configs/config2.yaml (skąd wziąć manifest i katalog danych)")
    parser.add_argument("--ckpt", required=True, help="ścieżka do checkpointu .ckpt")
    parser.add_argument("--split", default="test")
    parser.add_argument("--n", type=int, default=6, help="ile najgorszych obrazów narysować")
    parser.add_argument("--ids", nargs="*", default=[], help="dodatkowo narysuj te konkretne obrazy (id z manifestu)")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CrackSegModel.load_from_checkpoint(args.ckpt, map_location=device).to(device).eval()
    arch = model.hparams.arch
    dataset = Path(cfg["data"]["manifest"]).stem.replace("manifest_", "")
    tag = f"{dataset}_{arch.replace('+', 'Plus')}"

    ds = CrackDataset(cfg["data"]["manifest"], cfg["data"]["data_dir"], args.split)   # bez augmentacji
    df = evaluate(model, ds, device)

    out = Path(args.out)
    (out / "per_image").mkdir(parents=True, exist_ok=True)
    df[["id", "dice", "iou"]].to_csv(out / "per_image" / f"{tag}.csv", index=False)
    logger.info("%s: średni dice na %d obrazach = %.4f", tag, len(df), df["dice"].mean())

    # obrazy liczymy ponownie tylko dla wybranych przykładów (oszczędność pamięci)
    worst_idx = df.sort_values("dice").head(args.n)["idx"].tolist()
    worst = [predict_one(model, ds, i, device) for i in worst_idx]
    draw(worst, f"{arch} na {dataset}: {args.n} najgorszych obrazów ({args.split})", out / "figures" / f"{tag}_worst.png")
    if args.ids:
        picked_idx = df[df["id"].isin(args.ids)]["idx"].tolist()
        picked = [predict_one(model, ds, i, device) for i in picked_idx]
        draw(picked, f"{arch} na {dataset}: wybrane obrazy", out / "figures" / f"{tag}_picked.png")


if __name__ == "__main__":
    main()
