from typing import List, Literal, Tuple
import logging
from pathlib import Path
import numpy as np
import cv2
import pandas as pd


'''manifest structure;
id - simple sample (image-mask) identifier (key)
image - relative image path from /data dir
mask - relative mask path from /data dir
split - train / val / test; official split kept
height - sample height
width - sample width
mask_format - how mask encodes class - eg "01", "0255"
dataset - source dataset name: deep_crack or uav_crackx

code should be run from base project directory
'''

FileType = Literal["*.png", "*.jpg", "*.tiff", "*.jpeg"]

logger = logging.getLogger(__name__)


def inspect_sample(img: Path, mask: Path) -> dict:
    '''Returns pair metadata (size, mask format etc.)'''

    img_cv2 = cv2.imread(str(img), cv2.IMREAD_UNCHANGED)
    mask_cv2 = cv2.imread(str(mask), cv2.IMREAD_UNCHANGED)
    if img_cv2 is None:
        raise FileNotFoundError(f"failed to load image {img}")
    if mask_cv2 is None:
        raise FileNotFoundError(f"failed to load mask {mask}")

    img_height, img_width = img_cv2.shape[:2]
    shape_ok = img_cv2.shape[:2] == mask_cv2.shape[:2]

    img_channels = 1 if img_cv2.ndim == 2 else img_cv2.shape[2]

    values = np.unique(mask_cv2)
    values_set = set(values.tolist())
    if values_set <= {0, 1}:
        mask_format = "01"
    elif values_set <= {0, 255}:
        mask_format = "0255"
    else:
        mask_format = "gray"

    return {
        "height": img_height,
        "width": img_width,
        "mask_format": mask_format,
        "shape_ok": shape_ok,
        "img_channels": img_channels,
    }


def assign_split(ids_list, val_frac: float = 0.15, test_frac: float = 0.0, seed: int = 42):
    '''Randomly assign train/val/test splits to a list of ids.'''

    ids_sorted = sorted(ids_list)
    permutations = np.random.default_rng(seed).permutation(len(ids_sorted))
    test_n = round(test_frac * len(ids_sorted))
    val_n = round(val_frac * len(ids_sorted))

    shuffled = [ids_sorted[i] for i in permutations]
    test_ids = shuffled[:test_n]
    val_ids = shuffled[test_n:test_n + val_n]
    train_ids = shuffled[test_n + val_n:]

    splits = {i: "test" for i in test_ids}
    splits |= {i: "val" for i in val_ids}
    splits |= {i: "train" for i in train_ids}

    return [splits[i] for i in ids_list]

def build_deepcrack_manifest(data_dir: Path, val_frac: float = 0.15, seed: int = 42) -> pd.DataFrame:
    '''Build manifest for DeepCrack dataset.
    Expected structure:
        data_dir/train_img/*.jpg, data_dir/train_lab/*.png
        data_dir/test_img/*.jpg,  data_dir/test_lab/*.png
    '''

    rows: List[dict] = []

    for split_name, img_dir_name, mask_dir_name in [
        ("train", "train_img", "train_lab"),
        ("test",  "test_img",  "test_lab"),
    ]:
        img_dir = data_dir / img_dir_name
        mask_dir = data_dir / mask_dir_name

        if not img_dir.exists():
            logger.warning("Directory %s does not exist, skipping", img_dir)
            continue
        if not mask_dir.exists():
            logger.warning("Directory %s does not exist, skipping", mask_dir)
            continue

        img_paths = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
        mask_paths = sorted(mask_dir.glob("*.png")) + sorted(mask_dir.glob("*.jpg"))

        imgs = {p.stem: p for p in img_paths}
        masks = {p.stem: p for p in mask_paths}

        matching_ids = sorted(imgs.keys() & masks.keys())
        img_orphans = imgs.keys() - masks.keys()
        mask_orphans = masks.keys() - imgs.keys()

        if img_orphans:
            logger.warning("%d images without mask in %s: %s",
                           len(img_orphans), img_dir, sorted(img_orphans)[:10])
        if mask_orphans:
            logger.warning("%d masks without image in %s: %s",
                           len(mask_orphans), mask_dir, sorted(mask_orphans)[:10])

        for sample_id in matching_ids:
            img = imgs[sample_id]
            mask = masks[sample_id]
            meta = inspect_sample(img, mask)
            rows.append({
                "dataset": "deep_crack",
                "id": sample_id,
                "image": img.relative_to(data_dir).as_posix(),
                "mask": mask.relative_to(data_dir).as_posix(),
                "split": split_name,
                **meta,
            })
        logger.info("deep_crack %s: paired %d samples", split_name, len(matching_ids))

    df = pd.DataFrame(rows)

    if val_frac > 0 and not df.empty:
        is_train = df["split"] == "train"
        train_ids = df.loc[is_train, "id"].tolist()
        new_splits = assign_split(train_ids, val_frac=val_frac, test_frac=0.0, seed=seed)
        df.loc[is_train, "split"] = new_splits

    return df.sort_values(["split", "id"]).reset_index(drop=True)


def build_uavcrackx_manifest(data_dir: Path, val_frac: float = 0.15,
                             test_frac: float = 0.15, seed: int = 42) -> pd.DataFrame:
    '''Build manifest for UAV-CrackX dataset.
    Expected structure:
        data_dir/images/*.jpg   (all images: train + val from leftImg8bit)
        data_dir/masks/*.png    (masks only for train subset)
    '''

    rows: List[dict] = []

    img_dir = data_dir / "images"
    mask_dir = data_dir / "masks"

    if not img_dir.exists():
        logger.warning("Directory %s does not exist", img_dir)
        return pd.DataFrame()
    if not mask_dir.exists():
        logger.warning("Directory %s does not exist", mask_dir)
        return pd.DataFrame()

    img_paths = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    mask_paths = sorted(mask_dir.glob("*.png")) + sorted(mask_dir.glob("*.jpg"))

    imgs = {p.stem: p for p in img_paths}
    masks = {p.stem: p for p in mask_paths}

    matching_ids = sorted(imgs.keys() & masks.keys())
    img_orphans = imgs.keys() - masks.keys()
    mask_orphans = masks.keys() - imgs.keys()

    if img_orphans:
        logger.warning("%d images without mask in UAV-CrackX: %s",
                       len(img_orphans), sorted(img_orphans)[:10])
    if mask_orphans:
        logger.warning("%d masks without image in UAV-CrackX: %s",
                       len(mask_orphans), sorted(mask_orphans)[:10])

    # Only keep samples that have BOTH image and mask
    for sample_id in matching_ids:
        img = imgs[sample_id]
        mask = masks[sample_id]
        meta = inspect_sample(img, mask)
        rows.append({
            "dataset": "uav_crackx",
            "id": sample_id,
            "image": img.relative_to(data_dir).as_posix(),
            "mask": mask.relative_to(data_dir).as_posix(),
            "split": None,  # will be assigned randomly below
            **meta,
        })
    logger.info("uav_crackx: paired %d samples (with both image and mask)", len(matching_ids))

    df = pd.DataFrame(rows)

    if df.empty:
        return df

    # Randomly assign train/val/test splits (no official split for uav_crackx)
    all_ids = df["id"].tolist()
    new_splits = assign_split(all_ids, val_frac=val_frac, test_frac=test_frac, seed=seed)
    df["split"] = new_splits

    return df.sort_values(["split", "id"]).reset_index(drop=True)


def build_manifests(deepcrack_dir: Path, uavcrackx_dir: Path,
                    deepcrack_out: Path, uavcrackx_out: Path,
                    val_frac: float = 0.15, test_frac: float = 0.15,
                    seed: int = 42):
    '''Build and save manifests for both datasets.'''

    logger.info("Building DeepCrack manifest from %s", deepcrack_dir)
    df_deep = build_deepcrack_manifest(deepcrack_dir, val_frac=val_frac, seed=seed)
    deepcrack_out.parent.mkdir(parents=True, exist_ok=True)
    df_deep.to_csv(deepcrack_out, index=False)
    logger.info("Saved DeepCrack manifest with %d rows: %s",
                len(df_deep), df_deep["split"].value_counts().to_dict())

    logger.info("Building UAV-CrackX manifest from %s", uavcrackx_dir)
    df_uav = build_uavcrackx_manifest(uavcrackx_dir, val_frac=val_frac,
                                      test_frac=test_frac, seed=seed)
    uavcrackx_out.parent.mkdir(parents=True, exist_ok=True)
    df_uav.to_csv(uavcrackx_out, index=False)
    logger.info("Saved UAV-CrackX manifest with %d rows: %s",
                len(df_uav), df_uav["split"].value_counts().to_dict())

    return df_deep, df_uav


if __name__ == "__main__":
    from crackseg.logging_utils import setup_logging
    setup_logging()

    project_root = Path.cwd()
    deepcrack_dir = project_root / "data" / "raw" / "deepcrack"
    uavcrackx_dir = project_root / "data" / "raw" / "uavcrackx"
    deepcrack_out = project_root / "manifests" / "manifest_deepcrack.csv"
    uavcrackx_out = project_root / "manifests" / "manifest_uavcrackx.csv"

    build_manifests(
        deepcrack_dir=deepcrack_dir,
        uavcrackx_dir=uavcrackx_dir,
        deepcrack_out=deepcrack_out,
        uavcrackx_out=uavcrackx_out,
        val_frac=0.15,
        test_frac=0.15,
        seed=42,
    )