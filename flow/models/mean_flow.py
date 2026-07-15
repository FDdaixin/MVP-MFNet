import torch
import torch.nn.functional as F
from torch import nn

try:
    from torch.func import jvp
except Exception:  # PyTorch < 2.0 fallback
    try:
        from functorch import jvp
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "MeanFlowSeg requires torch.func.jvp (PyTorch >= 2.0) or functorch.jvp. "
            "Please install PyTorch 2.x, or install a functorch version compatible with your PyTorch."
        ) from exc

from flow.losses.loss import improved_soft_dice_cldice_prob as loss


def default(val, d):
    return val if val is not None else (d() if callable(d) else d)


class SCNPBinary(nn.Module):
    """
    Single-channel binary SCNP module.

    The MeanFlow backbone predicts continuous mask values rather than strict
    logits. SCNP is therefore provided as an optional auxiliary constraint and
    is disabled by default.
    """

    def __init__(self, dimensions="2D", neighborhood_size=3, kappa=1e6):
        super().__init__()

        if dimensions == "2D":
            self.mp = torch.nn.functional.max_pool2d
            self.ns = (neighborhood_size, neighborhood_size)
            self.st = (1, 1)
            self.pad = (neighborhood_size // 2, neighborhood_size // 2)
        elif dimensions == "3D":
            self.mp = torch.nn.functional.max_pool3d
            self.ns = (neighborhood_size, neighborhood_size, neighborhood_size)
            self.st = (1, 1, 1)
            self.pad = (
                neighborhood_size // 2,
                neighborhood_size // 2,
                neighborhood_size // 2,
            )
        else:
            raise ValueError("dimensions must be either '2D' or '3D'")

        self.kappa = float(kappa)

    def forward(self, logits, target):
        if logits.shape != target.shape:
            raise ValueError("logits and target must have the same shape")
        if logits.shape[1] != 1:
            raise ValueError("SCNPBinary only supports single-channel binary segmentation")

        target = target.float()

        t1 = -self.mp(
            -(logits * target + self.kappa * (1.0 - target)),
            self.ns,
            self.st,
            self.pad,
        )
        t2 = self.mp(
            logits * (1.0 - target) - self.kappa * target,
            self.ns,
            self.st,
            self.pad,
        )
        return t1 * target + t2 * (1.0 - target)


class MeanFlowSeg(nn.Module):
    """
    Conditional MeanFlow for retinal vessel segmentation.

    This implementation learns the MeanFlow average velocity field
    instead of a fixed residual ``delta = mask - image_projection``:

        u_theta(z_t, r, t, cond_img)

    Transport path:
        target = ground-truth vessel mask at t = 0
        source = conditioned image projected to mask space at t = 1
        z_t    = (1 - t) * target + t * source
        v      = d z_t / dt = source - target

    MeanFlow identity:
        u_target = v - (t - r) * d/dt u_theta(z_t, r, t, cond_img)

    Inference:
        source = cond_to_mask(cond_img)
        pred   = source - u_theta(source, r=0, t=1, cond_img)
    """

    def __init__(
        self,
        model,
        sampling_steps=1,
        loss_alpha=0.5,
        loss_beta=0.5,
        loss_gamma=1.0,
        meanflow_loss_weight=1.0,
        velocity_loss_weight=None,       # Backward-compatible alias.
        seg_loss_weight=1.0,
        scnp_loss_weight=0.0,
        use_scnp=False,
        scnp_dimensions="2D",
        scnp_neighborhood_size=3,
        x0_mode="project",
        inference_clamp=True,
        time_sampler="uniform",
        ratio_r_not_equal_t=0.75,
    ):
        super().__init__()

        self.model = model
        self.image_size = model.image_size
        self.mask_channels = model.mask_channels
        self.input_img_channels = model.input_img_channels
        self.self_condition = model.self_condition
        self.condition_mode = model.condition_mode

        # Retained for compatibility with existing validation and test calls.
        self.sampling_steps = sampling_steps
        self.x0_mode = x0_mode
        self.inference_clamp = inference_clamp
        self.time_sampler = time_sampler
        self.ratio_r_not_equal_t = float(ratio_r_not_equal_t)

        if not 0.0 <= self.ratio_r_not_equal_t <= 1.0:
            raise ValueError("ratio_r_not_equal_t must be in [0, 1]")

        if velocity_loss_weight is not None:
            meanflow_loss_weight = velocity_loss_weight

        self.meanflow_loss_weight = float(meanflow_loss_weight)
        self.seg_loss_weight = float(seg_loss_weight)
        self.scnp_loss_weight = float(scnp_loss_weight)
        self.use_scnp = bool(use_scnp)

        self.seg_loss = loss(
            alpha=loss_alpha,
            beta=loss_beta,
            gamma=loss_gamma,
        )

        if self.use_scnp and self.mask_channels != 1:
            raise ValueError("SCNPBinary only supports mask_channels == 1")

        self.scnp = None
        if self.use_scnp:
            self.scnp = SCNPBinary(
                dimensions=scnp_dimensions,
                neighborhood_size=scnp_neighborhood_size,
            )

        if x0_mode == "project":
            self.cond_to_mask = (
                nn.Identity()
                if self.input_img_channels == self.mask_channels
                else nn.Conv2d(
                    self.input_img_channels,
                    self.mask_channels,
                    kernel_size=1,
                )
            )
        elif x0_mode == "copy":
            if self.input_img_channels != self.mask_channels:
                raise ValueError("x0_mode='copy' requires input_img_channels == mask_channels")
            self.cond_to_mask = nn.Identity()
        else:
            raise ValueError(f"unknown x0_mode: {x0_mode}")

    @property
    def device(self):
        return next(self.parameters()).device

    def get_source(self, cond_img):
        """
        Map the conditioned image to mask space as the source endpoint at t = 1.
        """
        return self.cond_to_mask(cond_img)

    # Backward-compatible alias used by earlier code.
    def get_x0(self, cond_img):
        return self.get_source(cond_img)

    def sample_time_steps(self, batch_size, device):
        """
        Sample a MeanFlow interval [r, t] satisfying 0 <= r <= t <= 1.

        ratio_r_not_equal_t:
            Fraction of samples with r != t. The remaining samples use r = t, reducing the identity to standard flow matching.
        """
        if self.time_sampler == "uniform":
            time_samples = torch.rand(batch_size, 2, device=device)
        elif self.time_sampler == "logit_normal":
            time_samples = torch.sigmoid(torch.randn(batch_size, 2, device=device))
        else:
            raise ValueError(f"unknown time_sampler: {self.time_sampler}")

        sorted_samples, _ = torch.sort(time_samples, dim=1)
        r = sorted_samples[:, 0]
        t = sorted_samples[:, 1]

        if self.ratio_r_not_equal_t < 1.0:
            equal_mask = torch.rand(batch_size, device=device) > self.ratio_r_not_equal_t
            r = torch.where(equal_mask, t, r)

        return r, t

    def model_predictions(self, z, r, t=None, cond_img=None, x_self_cond=None):
        """
        Predict the average velocity u_theta(z_t, r, t, cond_img).

        The U-Net supports both call signatures:
            model(x, time, cond=...)          # Legacy single-time call.
            model(x, r, t, cond=...)         # MeanFlow interval call.
        """
        if t is None:
            t = r

        if self.condition_mode == "none":
            return self.model(z, r, t, cond=None, x_self_cond=x_self_cond)
        return self.model(z, r, t, cond=cond_img, x_self_cond=x_self_cond)

    def _prob_from_value(self, value):
        if self.inference_clamp:
            return torch.clamp(value, 0.0, 1.0)
        return value

    def p_losses(self, x1, cond_img):
        """
        x1: GT vessel mask, shape [B, 1, H, W], value range 0/1
        cond_img: input fundus image, shape [B, C, H, W]
        """
        batch_size = x1.shape[0]
        device = x1.device

        target = x1.float()                 # t = 0, vessel mask
        source = self.get_source(cond_img)  # t = 1, image projection in mask space
        
        # 0 <= r <= t <= 1
        r, t = self.sample_time_steps(batch_size, device)
        t_view = t.view(batch_size, 1, 1, 1)

        # z_t = (1 - t) * target + t * source
        z_t = (1.0 - t_view) * target + t_view * source
        v = source - target

        # Optional self-conditioning from a complete one-step mask prediction.
        x_self_cond = None
        if self.self_condition and torch.rand(1, device=device).item() < 0.5:
            with torch.no_grad():
                r_full = torch.zeros(batch_size, device=device)
                t_full = torch.ones(batch_size, device=device)
                u_full_tmp = self.model_predictions(
                    source,
                    r_full,
                    t_full,
                    cond_img=cond_img,
                    x_self_cond=None,
                )
                x_self_cond = self._prob_from_value(source - u_full_tmp).detach()

        # Compute d/dt u_theta(z_t, r, t) with tangent direction (v, 0, 1).
        # JVP returns both the primal output and tangent, avoiding an extra forward pass.
        def fn(current_z, current_r, current_t):
            return self.model_predictions(
                current_z,
                current_r,
                current_t,
                cond_img=cond_img,
                x_self_cond=x_self_cond,
            )

        u, dudt = jvp(
            fn,
            (z_t, r, t),
            (v, torch.zeros_like(r), torch.ones_like(t)),
        )

        time_diff = (t - r).view(batch_size, 1, 1, 1)
        u_target = v - time_diff * dudt

        loss_mf = F.mse_loss(u, u_target.detach())

        # Endpoint segmentation loss for one-step transport from t = 1 to t = 0.
        r_full = torch.zeros(batch_size, device=device)
        t_full = torch.ones(batch_size, device=device)
        u_full = self.model_predictions(
            source,
            r_full,
            t_full,
            cond_img=cond_img,
            x_self_cond=None,
        )
        pred_value = source - u_full
        pred_prob = self._prob_from_value(pred_value)

        loss_seg_raw = self.seg_loss(target, pred_prob)
        
        if self.use_scnp:
            # Use SCNP as an alternative endpoint segmentation objective.
            pred_scnp_value = self.scnp(pred_value.float(), target.float())
            pred_scnp_prob = self._prob_from_value(pred_scnp_value)
            loss_seg_used = self.seg_loss(target, pred_scnp_prob)
        else:
            # Otherwise use the standard endpoint segmentation objective.
            loss_seg_used = loss_seg_raw
        
        total_loss = (
            self.meanflow_loss_weight * loss_mf
            + self.seg_loss_weight * loss_seg_used
        )
        
        loss_seg_total = self.seg_loss_weight * loss_seg_used

        # Preserve the existing three-value training interface: total, flow, segmentation.
        return total_loss, loss_mf.detach(), loss_seg_total.detach()

    @torch.no_grad()
    def sample(self, cond_img, steps=None, return_logits=False):
        """
        One-step MeanFlow inference:
            source = cond_to_mask(cond_img)
            pred   = source - u_theta(source, r=0, t=1, cond_img)
        """
        cond_img = cond_img.to(self.device)
        if cond_img.ndim == 3:
            cond_img = cond_img.unsqueeze(1)

        source = self.get_source(cond_img)
        batch_size = source.shape[0]
        r = torch.zeros(batch_size, device=source.device)
        t = torch.ones(batch_size, device=source.device)

        u = self.model_predictions(
            source,
            r,
            t,
            cond_img=cond_img,
            x_self_cond=None,
        )
        pred_value = source - u

        if return_logits:
            return pred_value

        return self._prob_from_value(pred_value)

    def forward(self, img, cond_img, epoch=None, epochs=None):
        """
        img: GT mask
        cond_img: input fundus image
        """
        if img.ndim == 3:
            img = img.unsqueeze(1)
        if cond_img.ndim == 3:
            cond_img = cond_img.unsqueeze(1)

        img = img.to(self.device)
        cond_img = cond_img.to(self.device)

        _, _, h, w = img.shape

        if h != self.image_size or w != self.image_size:
            raise ValueError(f"mask spatial size must be {self.image_size}, got {(h, w)}")

        if cond_img.shape[2:] != (self.image_size, self.image_size):
            raise ValueError(f"image spatial size must be {(self.image_size, self.image_size)}")

        if img.shape[1] != self.mask_channels:
            raise ValueError(f"mask channels must be {self.mask_channels}")

        if cond_img.shape[1] != self.input_img_channels:
            raise ValueError(f"image channels must be {self.input_img_channels}")

        return self.p_losses(img, cond_img)
