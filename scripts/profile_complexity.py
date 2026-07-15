import argparse
import csv
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.optim import AdamW

from flow.models import MeanFlowSeg, Unet


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class InferenceWrapper(nn.Module):
    """
    Wrapper used to profile one-step MeanFlowSeg inference.
    """
    def __init__(self, model, sampling_steps=1):
        super().__init__()
        self.model = model
        self.sampling_steps = sampling_steps

    def forward(self, x):
        return self.model.sample(x, steps=self.sampling_steps)


def build_model(cfg, image_size=None):
    dataset_cfg = cfg["dataset"]
    model_cfg = cfg["model"]
    loss_cfg = cfg["loss"]
    sampling_cfg = cfg["sampling"]

    if image_size is None:
        image_size = dataset_cfg["crop_size"]

    unet = Unet(
        dim=model_cfg["dim"],
        image_size=image_size,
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

    return model


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6


def get_amp_context(device, mixed_precision):
    if device.type == "cuda" and mixed_precision == "fp16":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    elif device.type == "cuda" and mixed_precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    else:
        return nullcontext()


def profile_flops(model, dummy_img, sampling_steps):
    try:
        from thop import profile
    except ImportError:
        print("THOP is not installed. Install it with: pip install thop")
        return None, None

    model.eval()
    wrapper = InferenceWrapper(model, sampling_steps=sampling_steps).eval()

    with torch.no_grad():
        macs, params = profile(wrapper, inputs=(dummy_img,), verbose=False)

    macs_g = macs / 1e9
    flops_2x_g = macs * 2 / 1e9

    return macs_g, flops_2x_g


def profile_inference(model, dummy_img, sampling_steps, repeat=100, warmup=20):
    device = dummy_img.device
    model.eval()

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():
        for _ in range(warmup):
            _ = model.sample(dummy_img, steps=sampling_steps)

        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        start = time.perf_counter()

        for _ in range(repeat):
            _ = model.sample(dummy_img, steps=sampling_steps)

        if device.type == "cuda":
            torch.cuda.synchronize()

        end = time.perf_counter()

    time_per_img = (end - start) / repeat / dummy_img.shape[0]

    if device.type == "cuda":
        infer_mem = torch.cuda.max_memory_allocated() / 1024**2
    else:
        infer_mem = 0.0

    return infer_mem, time_per_img


def profile_training(model, dummy_img, dummy_mask, mixed_precision="no"):
    device = dummy_img.device

    optimizer = AdamW(model.parameters(), lr=2e-5, weight_decay=1e-6)
    model.train()

    # Warm up once so that AdamW initializes its optimizer state.
    optimizer.zero_grad(set_to_none=True)
    with get_amp_context(device, mixed_precision):
        loss, _, _ = model(dummy_mask, dummy_img)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # Measure peak training memory after warm-up.
    optimizer.zero_grad(set_to_none=True)
    with get_amp_context(device, mixed_precision):
        loss, _, _ = model(dummy_mask, dummy_img)

    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
        train_mem = torch.cuda.max_memory_allocated() / 1024**2
    else:
        train_mem = 0.0

    return train_mem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--model-name", type=str, default="Ours")
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()

    cfg = load_config(args.config)

    dataset_cfg = cfg["dataset"]
    model_cfg = cfg["model"]
    train_cfg = cfg["train"]
    sampling_cfg = cfg["sampling"]

    image_size = args.image_size if args.image_size is not None else dataset_cfg["crop_size"]
    train_batch_size = args.batch_size if args.batch_size is not None else train_cfg["batch_size"]
    input_channels = model_cfg["input_img_channels"]
    mask_channels = model_cfg["mask_channels"]
    sampling_steps = sampling_cfg.get("sampling_steps", 1)
    mixed_precision = train_cfg.get("mixed_precision", "no")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(cfg, image_size=image_size).to(device)

    dummy_img_infer = torch.randn(
        1, input_channels, image_size, image_size, device=device
    )

    dummy_img_train = torch.randn(
        train_batch_size, input_channels, image_size, image_size, device=device
    )

    dummy_mask_train = torch.rand(
        train_batch_size, mask_channels, image_size, image_size, device=device
    )

    dummy_mask_train = (dummy_mask_train > 0.5).float()

    params_m = count_params(model)

    macs_g, flops_2x_g = profile_flops(
        model,
        dummy_img_infer,
        sampling_steps=sampling_steps,
    )

    infer_mem_mb, time_s_img = profile_inference(
        model,
        dummy_img_infer,
        sampling_steps=sampling_steps,
        repeat=args.repeat,
        warmup=args.warmup,
    )

    train_mem_mb = profile_training(
        model,
        dummy_img_train,
        dummy_mask_train,
        mixed_precision=mixed_precision,
    )

    print("\n========== Model Complexity ==========")
    print(f"Model: {args.model_name}")
    print(f"Input size: {image_size} x {image_size}")
    print(f"Training batch size: {train_batch_size}")
    print(f"Params (M): {params_m:.2f}")

    if macs_g is not None:
        print(f"MACs (G): {macs_g:.2f}")
        print(f"FLOPs_2x (G): {flops_2x_g:.2f}")
        print("THOP reports MACs. Use MACs(G) as the conventional FLOPs entry, or FLOPs_2x(G) when counting multiplication and addition separately.")

    print(f"Training Memory (MB): {train_mem_mb:.2f}")
    print(f"Inference Memory (MB): {infer_mem_mb:.2f}")
    print(f"Time (s/img): {time_s_img:.6f}")
    print("======================================\n")

    save_dir = Path(cfg["save"]["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    csv_path = save_dir / "complexity_profile.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Model",
            "Params (M)",
            "MACs (G)",
            "FLOPs_2x (G)",
            "Training Memory (MB)",
            "Inference Memory (MB)",
            "Time (s/img)",
        ])
        writer.writerow([
            args.model_name,
            f"{params_m:.2f}",
            f"{macs_g:.2f}" if macs_g is not None else "N/A",
            f"{flops_2x_g:.2f}" if flops_2x_g is not None else "N/A",
            f"{train_mem_mb:.2f}",
            f"{infer_mem_mb:.2f}",
            f"{time_s_img:.6f}",
        ])

    print(f"Results saved to: {csv_path}")


if __name__ == "__main__":
    main()