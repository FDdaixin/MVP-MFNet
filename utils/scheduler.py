import torch


def create_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    num_step: int,
    epochs: int,
    warmup: bool = True,
    warmup_epochs: int = 1,
    warmup_factor: float = 1e-3,
) -> torch.optim.lr_scheduler.LambdaLR:
    if num_step <= 0 or epochs <= 0:
        raise ValueError("num_step and epochs must be positive")

    if not warmup:
        warmup_epochs = 0

    def lr_lambda(step: int) -> float:
        warmup_steps = warmup_epochs * num_step
        total_steps = epochs * num_step

        if warmup and step <= warmup_steps and warmup_steps > 0:
            alpha = float(step) / float(warmup_steps)
            return warmup_factor * (1.0 - alpha) + alpha

        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        return (1.0 - progress) ** 0.9

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
