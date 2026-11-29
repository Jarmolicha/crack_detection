"""Tworzy zawężony manifest DeepCrack (manifests/manifest_deepcrack_subset.csv).

Powód: pełny DeepCrack (8414 obrazów treningowych) trenuje się na GTX 1060 kilka godzin na model.
Zawężamy zbiór treningowy do tej samej liczby obrazów co UAV-CrackX (domyślnie 280 train / 60 val),
dzięki czemu (a) trening trwa minuty, (b) różnica między zbiorami wynika ze ŹRÓDŁA danych, a nie z ich ILOŚCI.
Zbiór testowy zostaje PEŁNY (1096), bo ocena jest tania, a im więcej obrazów testowych, tym mniejszy szum.

Losowanie jest deterministyczne (seed 42), więc każdy w grupie dostaje ten sam podzbiór.
Plik jest w repo, więc zwykle NIE trzeba tego uruchamiać ponownie.

    $env:PYTHONPATH='src'
    python -m crackseg.make_subset
"""
import argparse
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Zawężony manifest DeepCrack")
    parser.add_argument("--src", default="manifests/manifest_deepcrack.csv")
    parser.add_argument("--out", default="manifests/manifest_deepcrack_subset.csv")
    parser.add_argument("--n-train", type=int, default=280)
    parser.add_argument("--n-val", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.src, dtype={"mask_format": str})
    parts = []
    for split, n in [("train", args.n_train), ("val", args.n_val), ("test", None)]:
        part = df[df["split"] == split]
        if n is not None:
            part = part.sample(n=n, random_state=args.seed)      # losowo, bez warstw; seed = powtarzalność
        parts.append(part)
    out = pd.concat(parts).sort_values(["split", "id"]).reset_index(drop=True)
    Path(args.out).parent.mkdir(exist_ok=True)
    out.to_csv(args.out, index=False)
    logger.info("zapisano %s: %s", args.out, out["split"].value_counts().to_dict())


if __name__ == "__main__":
    main()
