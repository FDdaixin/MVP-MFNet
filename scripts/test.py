import argparse
from pathlib import Path

import os
import random

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as transforms
import yaml
from accelerate import Accelerator
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.transform import GammaCLAHE
from datasets import CHASEDB1Dataset, DRIVEDataset, STAREDataset
from flow.models import MeanFlowSeg, Unet
from utils import merge_tiles, tile_image
from flow.metrics.cldice import cldice_hard, dice_coefficient


DATASET_MAP = {
    "drive": DRIVEDataset,
    "stare": STAREDataset,
    "chasedb1": CHASEDB1Dataset,
}


def seed_everything(seed: int = 42, deterministic: bool = True):
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_dataset(name):
    try:
        return DATASET_MAP[name.lower()]
    except KeyError as exc:
        raise ValueError(f"Unknown dataset name: {name}") from exc


def build_transforms():
    image_transform = transforms.Compose([
        GammaCLAHE(gamma=1.5, clip_limit=2.0),
        transforms.ToTensor(),
    ])
    mask_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: (x > 0.5).float()),
    ])
    return image_transform, mask_transform


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    dataset_cfg = cfg["dataset"]
    model_cfg = cfg["model"]
    loss_cfg = cfg["loss"]
    sampling_cfg = cfg["sampling"]

    if "test" not in cfg:
        raise ValueError("Missing 'test' section in yaml config")

    test_cfg = cfg["test"]
    ckpt_path = test_cfg["checkpoint"]
    outdir = Path(test_cfg["inference_dir"])

    seed = int(cfg["dataset"].get("seed", 42))
    seed_everything(seed, deterministic=True)

    accelerator = Accelerator(mixed_precision="no")

    image_transform, mask_transform = build_transforms()
    DatasetClass = build_dataset(dataset_cfg["name"])

    dataset_test = DatasetClass(
        dataset_cfg["root"],
        split="test",
        image_transform=image_transform,
        mask_transform=mask_transform,
        augment=False,
        crop_size=dataset_cfg["crop_size"],
        overlap=dataset_cfg["overlap"],
    )
    test_loader = DataLoader(dataset_test, batch_size=1, shuffle=False)

    unet = Unet(
        dim=model_cfg["dim"],
        image_size=dataset_cfg["crop_size"],
        dim_mult=tuple(model_cfg["dim_mult"]),
        mask_channels=model_cfg["mask_channels"],
        input_img_channels=model_cfg["input_img_channels"],
        self_condition=model_cfg["self_condition"],
        condition_mode=model_cfg["condition_mode"],
        resnet_block_groups=model_cfg["resnet_block_groups"],
    )

    model = MeanFlowSeg(
        unet,
        sampling_steps=sampling_cfg.get("sampling_steps", 1),
        loss_alpha=loss_cfg.get("loss_alpha", 0.5),
        loss_beta=loss_cfg.get("loss_beta", 0.5),
        loss_gamma=loss_cfg.get("loss_gamma", 1.0),
        meanflow_loss_weight=loss_cfg.get("meanflow_loss_weight", 1.0),
        seg_loss_weight=loss_cfg.get("seg_loss_weight", 1.0),
        scnp_loss_weight=loss_cfg.get("scnp_loss_weight", 0.0),
        use_scnp=loss_cfg.get("use_scnp", False),
        scnp_dimensions=loss_cfg.get("scnp_dimensions", "2D"),
        scnp_neighborhood_size=loss_cfg.get("scnp_neighborhood_size", 3),
        x0_mode=model_cfg.get("x0_mode", "project"),
        inference_clamp=sampling_cfg.get("inference_clamp", True),
        time_sampler=sampling_cfg.get("time_sampler", "uniform"),
        ratio_r_not_equal_t=sampling_cfg.get("ratio_r_not_equal_t", 0.75),
    )

    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    outdir.mkdir(parents=True, exist_ok=True)
    metrics_file = outdir / "test_metrics.txt"

    with open(metrics_file, "w", encoding="utf-8") as f:
        f.write("Img\tAccuracy\tPrecision\tSensitivity\tSpecificity\tF1\tDice\tclDice\tAUC\n")

    all_metrics = []

    for idx, batch in enumerate(tqdm(test_loader, desc="Testing")):
        images, masks, filenames = batch

        large_image = images.squeeze(0).permute(1, 2, 0).cpu().numpy()
        original_h, original_w = large_image.shape[:2]

        tiles, _, pad_shape = tile_image(
            large_image,
            tile_size=dataset_cfg["crop_size"],
            overlap=dataset_cfg["overlap"]
        )

        pred_tiles = []
        for tile in tiles:
            tile_tensor = (
                torch.from_numpy(tile)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .float()
                .to(accelerator.device)
            )

            with torch.no_grad():
                pred = model.sample(tile_tensor, steps=sampling_cfg["sampling_steps"])
                pred = pred.squeeze().float().cpu().numpy()

            pred_tiles.append(pred)

        merged_pred = merge_tiles(
            pred_tiles,
            pad_shape,
            (original_h, original_w),
            tile_size=dataset_cfg["crop_size"],
            overlap=dataset_cfg["overlap"],
        )
        merged_pred = np.clip(merged_pred, 0.0, 1.0)
        merged_bin = (merged_pred > 0.7).astype(np.uint8)

        filename = filenames[0] if isinstance(filenames, (list, tuple)) else str(filenames)

        orig_image = (large_image * 255).astype(np.uint8)
        cv2.imwrite(str(outdir / f"{filename}_original.png"), orig_image)
        cv2.imwrite(str(outdir / f"{filename}_probability.png"), (merged_pred * 255).astype(np.uint8))
        cv2.imwrite(str(outdir / f"{filename}_prediction.png"), merged_bin * 255)

        mask_np = masks.squeeze().cpu().numpy().astype(np.uint8)
        cv2.imwrite(str(outdir / f"{filename}_mask.png"), mask_np * 255)

        overlay = orig_image.copy()
        if overlay.ndim == 2:
            overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2RGB)
        elif overlay.shape[-1] == 1:
            overlay = cv2.cvtColor(overlay.squeeze(-1), cv2.COLOR_GRAY2RGB)
        overlay[merged_bin == 1, :] = [255, 0, 0]
        cv2.imwrite(str(outdir / f"{filename}_overlay.png"), overlay)

        mask_flat = mask_np.flatten()
        pred_flat = merged_bin.flatten()
        prob_flat = merged_pred.flatten()

        acc = accuracy_score(mask_flat, pred_flat)
        precision = precision_score(mask_flat, pred_flat, zero_division=0)
        sensitivity = recall_score(mask_flat, pred_flat, zero_division=0)
        specificity = recall_score(mask_flat, pred_flat, pos_label=0, zero_division=0)
        f1 = f1_score(mask_flat, pred_flat, zero_division=0)
        dice = dice_coefficient(mask_flat, pred_flat)
        cldice = cldice_hard(mask_np, merged_bin)

        try:
            auc = roc_auc_score(mask_flat, prob_flat)
        except ValueError:
            auc = 0.0

        if idx < 5:
            fpr, tpr, _ = roc_curve(mask_flat, prob_flat)
            plt.figure()
            plt.plot(fpr, tpr, label=f"ROC curve (AUC = {auc:.4f})")
            plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title(f"ROC Curve - {filename}")
            plt.legend(loc="lower right")
            plt.grid(True)
            plt.savefig(outdir / f"{filename}_roc_curve.png")
            plt.close()

        metrics = (acc, precision, sensitivity, specificity, f1, dice, cldice, auc)
        all_metrics.append(metrics)

        with open(metrics_file, "a", encoding="utf-8") as f:
            f.write(
                f"{filename}\t{acc:.4f}\t{precision:.4f}\t{sensitivity:.4f}\t"
                f"{specificity:.4f}\t{f1:.4f}\t{dice:.4f}\t{cldice:.4f}\t{auc:.4f}\n"
            )

    avg = np.mean(all_metrics, axis=0)

    with open(metrics_file, "a", encoding="utf-8") as f:
        f.write(
            "\nAverage Metrics:\t"
            f"{avg[0]:.4f}\t"
            f"{avg[1]:.4f}\t"
            f"{avg[2]:.4f}\t"
            f"{avg[3]:.4f}\t"
            f"{avg[4]:.4f}\t"
            f"{avg[5]:.4f}\t"
            f"{avg[6]:.4f}\t"
            f"{avg[7]:.4f}\t"
        )

    print("Average Metrics:")
    print(f"Accuracy:    {avg[0]:.4f}")
    print(f"Precision:   {avg[1]:.4f}")
    print(f"Sensitivity: {avg[2]:.4f}")
    print(f"Specificity: {avg[3]:.4f}")
    print(f"F1 Score:    {avg[4]:.4f}")
    print(f"Dice:        {avg[5]:.4f}")
    print(f"clDice:      {avg[6]:.4f}")
    print(f"AUC:         {avg[7]:.4f}")


if __name__ == "__main__":
    main()