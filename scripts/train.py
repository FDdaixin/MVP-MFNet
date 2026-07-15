import argparse
import os
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as transforms
import yaml
from accelerate import Accelerator
from sklearn.metrics import accuracy_score, precision_score, recall_score
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.transform import GammaCLAHE
from datasets import CHASEDB1Dataset, DRIVEDataset, STAREDataset
from flow.models import MeanFlowSeg, Unet
from utils import create_lr_scheduler, merge_tiles, tile_image


DATASET_MAP = {
    "drive": DRIVEDataset,
    "stare": STAREDataset,
    "chasedb1": CHASEDB1Dataset,
}


def load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_dataset(name: str):
    try:
        return DATASET_MAP[name.lower()]
    except KeyError as exc:
        raise ValueError(f"Unknown dataset name: {name}") from exc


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


def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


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


def append_log(log_file: Path, text: str):
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(text + "\n")


def write_config_log(log_file: Path, cfg: dict, args_config: str, save_dir: Path):
    """
    Append the complete YAML configuration to ``train_log.txt`` and
    save a copy as ``used_config.yaml`` in the experiment directory.
    """
    used_config_path = save_dir / "used_config.yaml"

    with open(used_config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            cfg,
            f,
            allow_unicode=True,
            sort_keys=False,
            default_flow_style=False,
        )

    with open(log_file, "a", encoding="utf-8") as f:
        f.write("========== Full YAML Config ==========\n")
        f.write(f"Original config file: {args_config}\n")
        f.write(f"Copied config file: {used_config_path}\n\n")
        f.write(
            yaml.safe_dump(
                cfg,
                allow_unicode=True,
                sort_keys=False,
                default_flow_style=False,
            )
        )
        f.write("======================================\n\n")


def build_effective_params_message(
    dataset_cfg,
    model_cfg,
    train_cfg,
    loss_cfg,
    sampling_cfg,
    save_cfg,
    seed,
):
    """
    Record the effective runtime parameters, including defaults that
    may not be explicitly specified in the YAML file.
    """
    msg = (
        "========== Effective Training Parameters ==========\n"
        f"dataset.name: {dataset_cfg['name']}\n"
        f"dataset.root: {dataset_cfg['root']}\n"
        f"dataset.seed: {seed}\n"
        f"dataset.crop_size: {dataset_cfg['crop_size']}\n"
        f"dataset.overlap: {dataset_cfg['overlap']}\n"
        f"dataset.augment: {dataset_cfg.get('augment', True)}\n"
        f"dataset.image_mode: {dataset_cfg.get('image_mode', 'not specified')}\n"
        "\n"
        f"model.dim: {model_cfg['dim']}\n"
        f"model.dim_mult: {model_cfg['dim_mult']}\n"
        f"model.mask_channels: {model_cfg['mask_channels']}\n"
        f"model.input_img_channels: {model_cfg['input_img_channels']}\n"
        f"model.self_condition: {model_cfg['self_condition']}\n"
        f"model.condition_mode: {model_cfg['condition_mode']}\n"
        f"model.x0_mode: {model_cfg.get('x0_mode', 'project')}\n"
        f"model.resnet_block_groups: {model_cfg['resnet_block_groups']}\n"
        "\n"
        f"train.epochs: {train_cfg['epochs']}\n"
        f"train.batch_size: {train_cfg['batch_size']}\n"
        f"train.learning_rate: {train_cfg['learning_rate']}\n"
        f"train.weight_decay: {train_cfg['weight_decay']}\n"
        f"train.adam_beta_1: {train_cfg['adam_beta_1']}\n"
        f"train.adam_beta_2: {train_cfg['adam_beta_2']}\n"
        f"train.adam_epsilon: {train_cfg['adam_epsilon']}\n"
        f"train.gradient_accumulation_steps: {train_cfg['gradient_accumulation_steps']}\n"
        f"train.mixed_precision: {train_cfg['mixed_precision']}\n"
        f"train.num_workers: {train_cfg.get('num_workers', 0)}\n"
        f"train.pin_memory: {train_cfg.get('pin_memory', True)}\n"
        "\n"
        f"loss.loss_alpha: {loss_cfg.get('loss_alpha', 0.5)}\n"
        f"loss.loss_beta: {loss_cfg.get('loss_beta', 0.5)}\n"
        f"loss.loss_gamma: {loss_cfg.get('loss_gamma', 1.0)}\n"
        f"loss.meanflow_loss_weight: {loss_cfg.get('meanflow_loss_weight', 1.0)}\n"
        f"loss.seg_loss_weight: {loss_cfg.get('seg_loss_weight', 1.0)}\n"
        f"loss.use_scnp: {loss_cfg.get('use_scnp', False)}\n"
        f"loss.scnp_loss_weight: {loss_cfg.get('scnp_loss_weight', 0.0)}\n"
        f"loss.scnp_dimensions: {loss_cfg.get('scnp_dimensions', '2D')}\n"
        f"loss.scnp_neighborhood_size: {loss_cfg.get('scnp_neighborhood_size', 3)}\n"
        "\n"
        f"sampling.sampling_steps: {sampling_cfg.get('sampling_steps', 1)}\n"
        f"sampling.inference_clamp: {sampling_cfg.get('inference_clamp', True)}\n"
        f"sampling.time_sampler: {sampling_cfg.get('time_sampler', 'uniform')}\n"
        f"sampling.ratio_r_not_equal_t: {sampling_cfg.get('ratio_r_not_equal_t', 0.75)}\n"
        "\n"
        f"save.save_dir: {save_cfg['save_dir']}\n"
        f"save.val_every: {save_cfg['val_every']}\n"
        f"save.save_epoch: {save_cfg['save_epoch']}\n"
        f"save.save_every: {save_cfg['save_every']}\n"
        f"save.load_model_from: {save_cfg.get('load_model_from', None)}\n"
        "====================================================\n"
    )
    return msg


@torch.no_grad()
def validate_epoch(
    model,
    loader,
    accelerator,
    img_size: int,
    overlap: float,
    sampling_steps: int,
    save_dir=None,
    epoch: int = 0,
):
    model.eval()

    metrics = {
        "acc": [],
        "precision": [],
        "sensitivity": [],
        "specificity": [],
    }

    vis_dir = None
    if save_dir is not None and accelerator.is_main_process:
        vis_dir = Path(save_dir) / "val_picture"
        vis_dir.mkdir(parents=True, exist_ok=True)

    for idx, batch in enumerate(
        tqdm(loader, disable=not accelerator.is_local_main_process, desc="Val")
    ):
        images, masks, *_ = batch

        large_image = images.squeeze(0).permute(1, 2, 0).cpu().numpy()
        original_h, original_w = large_image.shape[:2]

        tiles, _, pad_shape = tile_image(
            large_image,
            tile_size=img_size,
            overlap=overlap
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

            pred = model.sample(tile_tensor, steps=sampling_steps)
            pred = pred.squeeze().float().cpu().numpy()
            pred_tiles.append(pred)

        merged_pred = merge_tiles(
            pred_tiles,
            pad_shape,
            (original_h, original_w),
            tile_size=img_size,
            overlap=overlap
        )
        merged_bin = (merged_pred > 0.5).astype(np.uint8)

        mask_np = masks.squeeze().cpu().numpy().astype(np.uint8)
        mask_flat = mask_np.flatten()
        pred_flat = merged_bin.flatten()

        metrics["acc"].append(accuracy_score(mask_flat, pred_flat))
        metrics["precision"].append(precision_score(mask_flat, pred_flat, zero_division=0))
        metrics["sensitivity"].append(recall_score(mask_flat, pred_flat, zero_division=0))
        metrics["specificity"].append(recall_score(mask_flat, pred_flat, pos_label=0, zero_division=0))

        if vis_dir is not None:
            import cv2
            cv2.imwrite(
                str(vis_dir / f"epoch{epoch}_img{idx}_prob.png"),
                (merged_pred * 255).astype(np.uint8)
            )
            cv2.imwrite(
                str(vis_dir / f"epoch{epoch}_img{idx}_binary.png"),
                merged_bin * 255
            )

    return {k: float(np.mean(v)) if len(v) > 0 else 0.0 for k, v in metrics.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)

    dataset_cfg = cfg["dataset"]
    model_cfg = cfg["model"]
    train_cfg = cfg["train"]
    loss_cfg = cfg["loss"]
    sampling_cfg = cfg["sampling"]
    save_cfg = cfg["save"]

    seed = int(dataset_cfg.get("seed", 42))
    seed_everything(seed, deterministic=True)

    generator = torch.Generator()
    generator.manual_seed(seed)

    save_dir = Path(save_cfg["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    accelerator = Accelerator(
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        mixed_precision=train_cfg["mixed_precision"],
    )

    log_file = save_dir / "train_log.txt"

    if accelerator.is_main_process:
        with open(log_file, "w", encoding="utf-8") as f:
            f.write("========== Training Log ==========\n")
            f.write(f"Config file: {args.config}\n")
            f.write(f"Save dir: {save_dir}\n")
            f.write(f"Seed: {seed}\n")
            f.write(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("==================================\n\n")

        write_config_log(log_file, cfg, args.config, save_dir)

    accelerator.wait_for_everyone()

    DatasetClass = build_dataset(dataset_cfg["name"])
    image_transform, mask_transform = build_transforms()

    dataset_train = DatasetClass(
        dataset_cfg["root"],
        split="train",
        image_transform=image_transform,
        mask_transform=mask_transform,
        augment=dataset_cfg.get("augment", True),
        crop_size=dataset_cfg["crop_size"],
        overlap=dataset_cfg["overlap"],
    )

    dataset_valid = DatasetClass(
        dataset_cfg["root"],
        split="val",
        image_transform=image_transform,
        mask_transform=mask_transform,
        augment=False,
        crop_size=dataset_cfg["crop_size"],
        overlap=dataset_cfg["overlap"],
    )

    num_workers = int(train_cfg.get("num_workers", 0))
    pin_memory = bool(train_cfg.get("pin_memory", True))

    train_loader = DataLoader(
        dataset_train,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=generator,
        drop_last=False,
    )

    valid_loader = DataLoader(
        dataset_valid,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=generator,
        drop_last=False,
    )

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

    if accelerator.is_main_process:
        effective_msg = build_effective_params_message(
            dataset_cfg=dataset_cfg,
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            loss_cfg=loss_cfg,
            sampling_cfg=sampling_cfg,
            save_cfg=save_cfg,
            seed=seed,
        )
        append_log(log_file, effective_msg)

    optimizer = AdamW(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        betas=(train_cfg["adam_beta_1"], train_cfg["adam_beta_2"]),
        weight_decay=train_cfg["weight_decay"],
        eps=train_cfg["adam_epsilon"],
    )

    model, optimizer, train_loader, valid_loader = accelerator.prepare(
        model, optimizer, train_loader, valid_loader
    )

    ckpt_path = save_cfg.get("load_model_from")
    if ckpt_path:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        accelerator.unwrap_model(model).load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        msg = f"Loaded checkpoint: {ckpt_path}"
        accelerator.print(msg)
        if accelerator.is_main_process:
            append_log(log_file, msg)

    lr_scheduler = create_lr_scheduler(
        optimizer,
        len(train_loader),
        train_cfg["epochs"],
        warmup=True
    )

    train_losses = []
    epoch_times = []
    start_time = time.time()

    best_acc = -1.0
    best_metrics = None

    for epoch in range(train_cfg["epochs"]):
        epoch_start_time = time.time()

        model.train()
        total_loss = 0.0
        total_v = 0.0
        total_seg = 0.0
        total_steps = 0

        train_bar = tqdm(
            train_loader,
            disable=not accelerator.is_local_main_process,
            desc=f"Train {epoch + 1}/{train_cfg['epochs']}"
        )

        for images, masks in train_bar:
            with accelerator.accumulate(model):
                loss, loss_v, loss_seg = model(masks, images)

                accelerator.backward(loss)

                optimizer.step()
                optimizer.zero_grad()
                lr_scheduler.step()

            total_loss += loss.item()
            total_v += loss_v.item()
            total_seg += loss_seg.item()
            total_steps += 1

            if total_steps > 0:
                train_bar.set_postfix(
                    loss=f"{total_loss / total_steps:.6f}",
                    loss_v=f"{total_v / total_steps:.6f}",
                    loss_seg=f"{total_seg / total_steps:.6f}",
                    lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                )

        avg_loss = total_loss / max(total_steps, 1)
        avg_loss_v = total_v / max(total_steps, 1)
        avg_loss_seg = total_seg / max(total_steps, 1)
        train_losses.append(avg_loss)

        train_msg = (
            f"Epoch {epoch + 1}/{train_cfg['epochs']} | "
            f"loss={avg_loss:.6f} | "
            f"loss_v={avg_loss_v:.6f} | "
            f"loss_seg={avg_loss_seg:.6f} | "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )
        accelerator.print(train_msg)
        if accelerator.is_main_process:
            append_log(log_file, train_msg)

        val_metrics = None
        if epoch % save_cfg["val_every"] == 0:
            val_metrics = validate_epoch(
                accelerator.unwrap_model(model),
                valid_loader,
                accelerator,
                dataset_cfg["crop_size"],
                dataset_cfg["overlap"],
                sampling_cfg["sampling_steps"],
                save_dir=save_dir,
                epoch=epoch,
            )

            val_msg = "[Val] " + " | ".join(
                f"{k}={v:.4f}" for k, v in val_metrics.items()
            )
            accelerator.print(val_msg)
            if accelerator.is_main_process:
                append_log(log_file, val_msg)

            if val_metrics["acc"] > best_acc:
                best_acc = val_metrics["acc"]
                best_metrics = val_metrics.copy()

                if accelerator.is_main_process:
                    best_path = save_dir / "best_acc.pt"
                    torch.save(
                        {
                            "epoch": epoch,
                            "model_state_dict": accelerator.unwrap_model(model).state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "best_metrics": best_metrics,
                            "config": cfg,
                        },
                        best_path,
                    )
                    append_log(
                        log_file,
                        f"[Save Best] epoch={epoch} | path={best_path} | "
                        + " | ".join(f"{k}={v:.4f}" for k, v in best_metrics.items())
                    )

        if (
            accelerator.is_main_process
            and epoch >= save_cfg["save_epoch"]
            and epoch % save_cfg["save_every"] == 0
        ):
            ckpt_save_path = save_dir / f"epoch{epoch}.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": accelerator.unwrap_model(model).state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_metrics": val_metrics,
                    "config": cfg,
                },
                ckpt_save_path,
            )
            append_log(log_file, f"[Save Ckpt] epoch={epoch} | path={ckpt_save_path}")

        epoch_time = time.time() - epoch_start_time
        epoch_times.append(epoch_time)

        recent_epochs = min(5, len(epoch_times))
        avg_epoch_time = sum(epoch_times[-recent_epochs:]) / recent_epochs
        remaining_epochs = train_cfg["epochs"] - (epoch + 1)
        remaining_time = avg_epoch_time * remaining_epochs

        time_msg = (
            f"Epoch time: {epoch_time:.2f}s | "
            f"Estimated remaining time: {time.strftime('%H:%M:%S', time.gmtime(remaining_time))}"
        )
        accelerator.print(time_msg)
        if accelerator.is_main_process:
            append_log(log_file, time_msg)
            append_log(log_file, "-" * 80)

    total_time = time.time() - start_time
    total_msg = f"Total training time: {total_time / 60:.2f} minutes"
    accelerator.print(total_msg)
    if accelerator.is_main_process:
        append_log(log_file, total_msg)

    if best_metrics is not None:
        best_msg = "[Best Acc] " + " | ".join(
            f"{k}={v:.4f}" for k, v in best_metrics.items()
        )
        accelerator.print(best_msg)
        if accelerator.is_main_process:
            append_log(log_file, best_msg)

    if accelerator.is_main_process:
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, len(train_losses) + 1), train_losses, label="Train Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training Loss Curve")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(save_dir / "train_loss_curve.png", dpi=200)
        plt.close()

        append_log(log_file, f"[Save Figure] path={save_dir / 'train_loss_curve.png'}")


if __name__ == "__main__":
    main()