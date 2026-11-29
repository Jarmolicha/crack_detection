import logging
import yaml
import argparse
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
from lightning.pytorch.loggers import MLFlowLogger
from pathlib import Path
from crackseg.datamodule import CrackDataModule
from crackseg.model import CrackSegModel
from crackseg.logging_utils import setup_logging
from datetime import datetime


logger = logging.getLogger(__name__)


# Trzy architektury do porównania (wymaganie z task.txt)
ARCHITECTURES = ["Unet", "FPN", "DeepLabV3+"]


def load_yaml_config(yaml_path: Path) -> dict:
    '''safely parse yaml based parameters'''
    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except yaml.YAMLError as exc:
        logger.exception("Failed to parse config %s", yaml_path)
        raise


def build_mlf_logger(ml_config: dict) -> MLFlowLogger:
    '''utility function to build ml logger based on dict'''
    return MLFlowLogger(**ml_config)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CLI for crack detection training")
    parser.add_argument("config", nargs="?", default="configs/base.yaml",
                        help="path to YAML config (configs/base.yaml = deepcrack, configs/config2.yaml = uavcrackx)")
    parser.add_argument("--arch", choices=ARCHITECTURES, default=None,
                        help="override architecture (default: from config file)")
    parser.add_argument("--run-all", action="store_true",
                        help="run all 3 architectures × 2 datasets = 6 experiments")
    return parser


def build_callbacks(cfg: dict) -> list[L.Callback]:
    cb = cfg["callbacks"]
    checkpoint = ModelCheckpoint(monitor=cb["monitor"], mode=cb["mode"], save_top_k=cb["save_top_k"])
    early_stopping = EarlyStopping(monitor=cb["monitor"], mode=cb["mode"], patience=cb["patience"])
    return [checkpoint, early_stopping]


def run_experiment(cfg_path: Path, arch: str | None = None) -> dict:
    '''Run a single training experiment and return test metrics.'''
    cfg = load_yaml_config(cfg_path)

    # Override architecture if requested
    if arch is not None:
        cfg["model"]["arch"] = arch

    run_name = cfg["mlflow"].get("run_name", "experiment")
    cfg["mlflow"]["run_name"] = f"{run_name}_{cfg['model']['arch']}"

    log_file = Path("logs") / f"train_{datetime.now().strftime('%Y%m%d-%H%M%S')}.log"
    setup_logging(level="INFO", log_file=log_file)
    logger.info("Logging to %s", log_file)

    L.seed_everything(cfg["seed"])

    mlf = build_mlf_logger(cfg["mlflow"])
    mlf.experiment.log_artifact(mlf.run_id, cfg_path)

    callbacks = build_callbacks(cfg)
    dm = CrackDataModule(**cfg["data"])
    model = CrackSegModel(**cfg["model"])
    trainer = L.Trainer(**cfg["trainer"], logger=mlf, callbacks=callbacks)

    logger.info("Starting training: arch=%s, config=%s", cfg["model"]["arch"], cfg_path)
    trainer.fit(model, dm)
    test_metrics = trainer.test(model, dm, ckpt_path="best")

    logger.info("Finished training: arch=%s, test_metrics=%s", cfg["model"]["arch"], test_metrics)
    return test_metrics


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.run_all:
        # Uruchom wszystkie 6 eksperymentów: 3 architektury × 2 zbiory danych
        results = {}
        for config_name, config_path in [("deepcrack", Path("configs/base.yaml")),
                                         ("uavcrackx", Path("configs/config2.yaml"))]:
            for arch in ARCHITECTURES:
                key = f"{config_name}_{arch}"
                logger.info("=" * 60)
                logger.info("EXPERIMENT: %s", key)
                logger.info("=" * 60)
                try:
                    results[key] = run_experiment(config_path, arch=arch)
                except Exception as exc:
                    logger.exception("Experiment %s failed: %s", key, exc)
                    results[key] = None

        # Podsumowanie porównania
        logger.info("=" * 60)
        logger.info("PODSUMOWANIE PORÓWNANIA MODELI")
        logger.info("=" * 60)
        for key, metrics in results.items():
            if metrics is not None:
                logger.info("%s: %s", key, metrics)
            else:
                logger.info("%s: FAILED", key)
    else:
        # Pojedynczy eksperyment
        run_experiment(Path(args.config), arch=args.arch)


if __name__ == "__main__":
    main()