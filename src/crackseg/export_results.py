"""Eksport wyników treningów z MLflow do małych plików JSON (results/*.json), które można commitować.

Uruchomienie z głównego folderu projektu (po swoim treningu):
    $env:PYTHONPATH='src'
    python -m crackseg.export_results

Powstaje jeden plik na kombinację (zbiór, architektura), np. results/uavcrackx_Unet.json,
więc osoby puszczające różne kombinacje nie powodują konfliktów w gicie.
Skrypt bierze tylko zakończone runy z eksperymentu "crackseg" (ostatni dla danej kombinacji).
"""
import argparse
import json
import logging
from pathlib import Path

import mlflow

logger = logging.getLogger(__name__)

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "crackseg"


def dataset_name(manifest: str) -> str:
    '''deepcrack / uavcrackx z nazwy pliku manifestu'''
    return Path(manifest).stem.replace("manifest_", "")


def find_best_ckpt(experiment_id: str, run_id: str) -> str | None:
    ckpts = sorted(Path("outputs", experiment_id, run_id, "checkpoints").glob("*.ckpt"))
    return ckpts[-1].as_posix() if ckpts else None


def export_run(client: mlflow.MlflowClient, run) -> dict:
    p = run.data.params
    # pełna historia val/dice -> najlepsza wartość i epoka, w której padła
    hist = client.get_metric_history(run.info.run_id, "val/dice")
    best = max(hist, key=lambda m: m.value) if hist else None
    epochs_run = len({m.step for m in hist}) if hist else 0
    # step w MLflow to globalny numer kroku, a nie epoka -> numer epoki bierzemy z metryki "epoch" z tego samego kroku
    epoch_at_step = {e.step: int(e.value) for e in client.get_metric_history(run.info.run_id, "epoch")}
    best_epoch = epoch_at_step.get(best.step) if best else None
    m = run.data.metrics
    return {
        "dataset": dataset_name(p["manifest"]),
        "arch": p["arch"],
        "encoder": p.get("encoder"),
        "lr": float(p["lr"]) if "lr" in p else None,
        "batch_size": int(p["batch_size"]) if "batch_size" in p else None,
        "crop": int(p["crop"]) if "crop" in p else None,
        "best_val_dice": best.value if best else None,
        "best_val_epoch": best_epoch,
        "epochs_run": epochs_run,
        "test_dice": m.get("test/dice"),
        "test_iou": m.get("test/iou"),
        "test_loss": m.get("test/loss"),
        "train_minutes": round((run.info.end_time - run.info.start_time) / 60000, 1),
        "mlflow_run_id": run.info.run_id,
        "best_ckpt": find_best_ckpt(run.info.experiment_id, run.info.run_id),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Eksport wyników z MLflow do results/*.json")
    parser.add_argument("--out", default="results", help="folder wyjściowy (domyślnie results)")
    args = parser.parse_args()

    mlflow.set_tracking_uri(TRACKING_URI)
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT)
    if exp is None:
        raise SystemExit(f"Brak eksperymentu '{EXPERIMENT}' w mlflow.db - uruchom z głównego folderu projektu po treningu.")

    runs = client.search_runs([exp.experiment_id], filter_string="attributes.status = 'FINISHED'",
                              order_by=["attributes.start_time ASC"])
    latest: dict[tuple[str, str], dict] = {}
    for run in runs:                                   # rosnąco po czasie: późniejszy run nadpisuje wcześniejszy
        if "arch" not in run.data.params or "test/dice" not in run.data.metrics:
            continue                                   # przerwany / niepełny run
        row = export_run(client, run)
        latest[(row["dataset"], row["arch"])] = row

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    for (ds, arch), row in latest.items():
        path = out / f"{ds}_{arch.replace('+', 'Plus')}.json"
        path.write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("%s  test/dice=%.4f  test/iou=%.4f  best val/dice=%.4f (epoka %s)  -> %s",
                    f"{ds}/{arch}", row["test_dice"], row["test_iou"], row["best_val_dice"], row["best_val_epoch"], path)
    if not latest:
        logger.warning("Nie znaleziono żadnego zakończonego runu z metrykami testowymi.")


if __name__ == "__main__":
    main()
