"""Porównanie 3 architektur na TYCH SAMYCH obrazach: obraz | maska | Unet | FPN | DeepLabV3+.

Wymóg z task.txt: obraz, maska, predykcja, wybrać przykłady, w których modele się mylą.
Domyślnie wybiera obrazy z NAJNIŻSZYM średnim dice po trzech modelach (spośród obrazów z pęknięciem w masce).
Można też narzucić obrazy (--ids), np. te same co dla modeli z drugiego zbioru, żeby pokazać różnicę w generalizacji.

    $env:PYTHONPATH='src'
    python -m crackseg.compare_models --trained-on uavcrackx --tested-on uavcrackx --n 4
    python -m crackseg.compare_models --trained-on deepcrack_subset --tested-on uavcrackx --ids <id1> <id2> ...

Wyniki: results/compare/<trained_on>_on_<tested_on>.png (+ .txt z id wybranych obrazów i dice każdego modelu).
Wymaga checkpointów lokalnie (pole best_ckpt w results/*.json).
"""
import argparse
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml

from crackseg.data import CrackDataset
from crackseg.model import CrackSegModel
from crackseg.predict_figures import denormalize, evaluate, predict_one

logger = logging.getLogger(__name__)

ARCHS = ["Unet", "FPN", "DeepLabV3+"]
CONFIGS = {"deepcrack_subset": "configs/base_subset.yaml", "uavcrackx": "configs/config2.yaml"}
NAMES = {"deepcrack_subset": "DeepCrack", "uavcrackx": "UAV-CrackX"}


def load_model(results: Path, trained_on: str, arch: str, device: str) -> CrackSegModel:
    info = json.loads((results / f"{trained_on}_{arch.replace('+', 'Plus')}.json").read_text(encoding="utf-8"))
    return CrackSegModel.load_from_checkpoint(info["best_ckpt"], map_location=device).to(device).eval()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description="Porównanie architektur na tych samych obrazach")
    p.add_argument("--trained-on", required=True, choices=list(CONFIGS))
    p.add_argument("--tested-on", required=True, choices=list(CONFIGS))
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--ids", nargs="*", default=[], help="narzuć obrazy (id z manifestu) zamiast wyboru najtrudniejszych")
    p.add_argument("--results", default="results")
    p.add_argument("--compact", action="store_true",
                   help="wariant na slajd: bez tytułu, duże czcionki z dice, zapis do <nazwa>_slide.png")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = Path(args.results)
    d = yaml.safe_load(open(CONFIGS[args.tested_on], encoding="utf-8"))["data"]
    ds = CrackDataset(d["manifest"], d["data_dir"], "test")
    models = {a: load_model(res, args.trained_on, a, device) for a in ARCHS}

    tables = {a: evaluate(m, ds, device).set_index("id") for a, m in models.items()}
    mean_dice = sum(t["dice"] for t in tables.values()) / len(ARCHS)

    if args.ids:
        ids = args.ids
    else:
        has_crack = {ds.split_samples_df.loc[i, "id"]: ds[i][1].sum().item() > 0 for i in range(len(ds))}
        cand = mean_dice[[has_crack[i] for i in mean_dice.index]]       # tylko obrazy z pęknięciem w masce
        ids = cand.sort_values().head(args.n).index.tolist()

    idx_of = {ds.split_samples_df.loc[i, "id"]: i for i in range(len(ds))}
    if args.compact:                                   # wysokość wiersza zależy od proporcji obrazów zbioru
        h0, w0 = ds[0][0].shape[-2:]
        figsize = (12, len(ids) * 12 / (2 + len(ARCHS)) * h0 / w0 + 0.7)
    else:
        figsize = (14, 2.9 * len(ids))
    fig, axes = plt.subplots(len(ids), 2 + len(ARCHS), figsize=figsize, squeeze=False)
    lines = []
    for r, img_id in enumerate(ids):
        i = idx_of[img_id]
        first = predict_one(models[ARCHS[0]], ds, i, device)
        axes[r][0].imshow(denormalize(first["_img"]))
        axes[r][1].imshow(first["_gt"], cmap="gray", vmin=0, vmax=1)
        if not args.compact:
            axes[r][0].set_ylabel(img_id[-18:], fontsize=7)
        row_txt = [img_id]
        for c, arch in enumerate(ARCHS):
            out = first if c == 0 else predict_one(models[arch], ds, i, device)
            axes[r][2 + c].imshow(out["_pred"], cmap="gray", vmin=0, vmax=1)
            axes[r][2 + c].set_xlabel(f"dice={out['dice']:.2f}", fontsize=22 if args.compact else 9)
            row_txt.append(f"{arch}={out['dice']:.3f}")
        lines.append("  ".join(row_txt))
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    for ax, name in zip(axes[0], ["obraz", "maska (prawda)"] + ARCHS):
        ax.set_title(name, fontsize=22 if args.compact else None)
    kind = "własny zbiór" if args.trained_on == args.tested_on else "zbiór OBCY (generalizacja)"
    if not args.compact:
        fig.suptitle(f"Modele trenowane na {NAMES[args.trained_on]}, test na {NAMES[args.tested_on]} ({kind})")
    fig.tight_layout(pad=0.4, h_pad=2.0 if args.compact else 1.08)
    out_dir = res / "compare"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.trained_on}_on_{args.tested_on}"
    png = out_dir / (f"{stem}_slide.png" if args.compact else f"{stem}.png")
    fig.savefig(png, dpi=150 if args.compact else 110)
    plt.close(fig)
    (out_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("zapisano %s\n%s", png, "\n".join(lines))


if __name__ == "__main__":
    main()
