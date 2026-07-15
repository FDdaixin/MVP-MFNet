import math
from functools import partial

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn


def exists(x):
    return x is not None


def default(val, d):
    return val if exists(val) else (d() if callable(d) else d)


def get_valid_groups(num_channels, groups):
    g = min(groups, num_channels)
    while num_channels % g != 0 and g > 1:
        g -= 1
    return g


class RearrangeLayer(nn.Module):
    def forward(self, x):
        b, c, h, w = x.shape
        if h % 2 != 0 or w % 2 != 0:
            raise ValueError("height and width must be even for downsample")

        x = x.view(b, c, h // 2, 2, w // 2, 2)
        x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
        return x.view(b, c * 4, h // 2, w // 2)


def up_sample(dim, dim_out=None):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(dim, default(dim_out, dim), kernel_size=3, padding=1),
    )


def down_sample(dim, dim_out=None):
    return nn.Sequential(
        RearrangeLayer(),
        nn.Conv2d(dim * 4, default(dim_out, dim), kernel_size=1),
    )


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        half_dim = self.dim // 2

        if half_dim == 0:
            return x[:, None]

        emb = math.log(10000) / max(half_dim - 1, 1)
        emb = torch.exp(torch.arange(half_dim, device=x.device) * -emb)
        emb = x[:, None].float() * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)

        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1), mode="constant")

        return emb


class Block(nn.Module):
    def __init__(self, dim, dim_out, groups=8):
        super().__init__()

        use_groups = get_valid_groups(dim_out, groups)

        self.proj = nn.Conv2d(dim, dim_out, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(use_groups, dim_out)
        self.act = nn.SiLU()

    def forward(self, x, scale_shift=None):
        x = self.proj(x)
        x = self.norm(x)

        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift

        return self.act(x)


class ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, time_emb_dim=None, groups=8):
        super().__init__()

        self.block1 = Block(dim, dim_out, groups=groups)
        self.block2 = Block(dim_out, dim_out, groups=groups)

        self.res_conv = (
            nn.Conv2d(dim, dim_out, kernel_size=1)
            if dim != dim_out
            else nn.Identity()
        )

        self.mlp = None
        if exists(time_emb_dim):
            self.mlp = nn.Sequential(
                nn.SiLU(),
                nn.Linear(time_emb_dim, dim_out * 2)
            )

    def forward(self, x, time_emb=None):
        scale_shift = None

        if exists(self.mlp) and exists(time_emb):
            time_emb = self.mlp(time_emb)
            time_emb = rearrange(time_emb, "b c -> b c 1 1")
            scale_shift = time_emb.chunk(2, dim=1)

        h = self.block1(x, scale_shift=scale_shift)
        h = self.block2(h)

        return h + self.res_conv(x)


# ----------------------------
# Directional convolution module
# ----------------------------
class DirectionalStripConv(nn.Module):
    def __init__(self, channels, kernel_size=3, direction="h", groups=8):
        super().__init__()

        assert direction in {"h", "v"}

        if direction == "h":
            k = (1, kernel_size)
            p = (0, kernel_size // 2)
        else:
            k = (kernel_size, 1)
            p = (kernel_size // 2, 0)

        use_groups = get_valid_groups(channels, groups)

        self.branch = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=k, padding=p, bias=False),
            nn.GroupNorm(use_groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(use_groups, channels),
            nn.SiLU(),
        )

    def forward(self, x):
        return self.branch(x)


class MultiDirectionStripGate(nn.Module):
    """
    Multi-directional strip convolutions with dynamic gating.

    Branches:
        h3, v3, h5, v5

    """

    def __init__(
        self,
        channels,
        groups=8,
        reduction=4,
        kernel_sizes=(3, 5),
        use_residual=True
    ):
        super().__init__()

        self.use_residual = use_residual

        branches = []
        for ks in kernel_sizes:
            branches.append(
                DirectionalStripConv(
                    channels,
                    kernel_size=ks,
                    direction="h",
                    groups=groups
                )
            )
            branches.append(
                DirectionalStripConv(
                    channels,
                    kernel_size=ks,
                    direction="v",
                    groups=groups
                )
            )

        self.branches = nn.ModuleList(branches)

        num_branches = len(self.branches)
        hidden = max(channels // reduction, 8)

        gate_groups = get_valid_groups(hidden, groups)
        out_groups = get_valid_groups(channels, groups)

        self.gate = nn.Sequential(
            nn.Conv2d(channels * num_branches, hidden, kernel_size=1, bias=False),
            nn.GroupNorm(gate_groups, hidden),
            nn.SiLU(),
            nn.Conv2d(hidden, num_branches, kernel_size=1, bias=True)
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(out_groups, channels),
            nn.SiLU()
        )

    def forward(self, x):
        feats = [branch(x) for branch in self.branches]

        cat_feats = torch.cat(feats, dim=1)
        gate_logits = self.gate(cat_feats)
        gate = torch.softmax(gate_logits, dim=1)

        fused = torch.zeros_like(feats[0])
        for i, feat in enumerate(feats):
            fused = fused + feat * gate[:, i:i + 1, :, :]

        out = self.out_proj(fused)

        if self.use_residual:
            out = out + x

        return out


# ----------------------------
# Global-context branch
# ----------------------------
class LargeKernelGlobalBlock(nn.Module):
    """
    Lightweight global-context block:

        1x1 Conv
        -> depthwise 7x7 Conv
        -> depthwise dilated 5x5 Conv
        -> 1x1 Conv

    """

    def __init__(self, channels, groups=8, expansion=2):
        super().__init__()

        hidden = channels * expansion

        in_groups = get_valid_groups(hidden, groups)
        out_groups = get_valid_groups(channels, groups)

        self.in_proj = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.GroupNorm(in_groups, hidden),
            nn.SiLU()
        )

        self.dw7 = nn.Sequential(
            nn.Conv2d(
                hidden,
                hidden,
                kernel_size=7,
                padding=3,
                groups=hidden,
                bias=False
            ),
            nn.GroupNorm(in_groups, hidden),
            nn.SiLU()
        )

        self.dw_dilated = nn.Sequential(
            nn.Conv2d(
                hidden,
                hidden,
                kernel_size=5,
                padding=4,
                dilation=2,
                groups=hidden,
                bias=False
            ),
            nn.GroupNorm(in_groups, hidden),
            nn.SiLU()
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.GroupNorm(out_groups, channels),
            nn.SiLU()
        )

    def forward(self, x):
        identity = x

        x = self.in_proj(x)
        x = self.dw7(x)
        x = self.dw_dilated(x)
        x = self.out_proj(x)

        return x + identity


class GlobalGate(nn.Module):
    """
    Generate a gate from global features to modulate local features.

    """

    def __init__(self, channels, groups=8, reduction=4):
        super().__init__()

        hidden = max(channels // reduction, 8)
        hidden_groups = get_valid_groups(hidden, groups)

        self.net = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.GroupNorm(hidden_groups, hidden),
            nn.SiLU(),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


# ----------------------------
# Encoder Stage
# Ablation variant:
#   - Optional global-context branch
#   - Optional directional convolution
# ----------------------------
class LocalGlobalEncoderStage(nn.Module):
    def __init__(
        self,
        dim_in,
        dim_out,
        time_emb_dim,
        groups=8,
        use_directional_refine=False,
        direction_kernel_sizes=(3, 5),
        global_expansion=2,
        is_last=False,
        use_global_branch=False,
    ):
        super().__init__()

        self.use_global_branch = use_global_branch

        # -------------------------
        # Local branch
        # -------------------------
        self.local_block1 = ResnetBlock(
            dim_in,
            dim_in,
            time_emb_dim=time_emb_dim,
            groups=groups
        )

        self.local_block2 = ResnetBlock(
            dim_in,
            dim_in,
            time_emb_dim=time_emb_dim,
            groups=groups
        )

        # -------------------------
        # Directional refine
                # -------------------------
        self.use_directional_refine = use_directional_refine

        if use_directional_refine:
            self.direction_refine = MultiDirectionStripGate(
                channels=dim_in,
                groups=groups,
                kernel_sizes=direction_kernel_sizes,
                use_residual=True,
            )
        else:
            self.direction_refine = nn.Identity()

        # -------------------------
        # Global branch
                # -------------------------
        if use_global_branch:
            self.global_proj = nn.Sequential(
                nn.Conv2d(dim_in, dim_in, kernel_size=1, bias=False),
                nn.GroupNorm(get_valid_groups(dim_in, groups), dim_in),
                nn.SiLU()
            )

            self.global_block = LargeKernelGlobalBlock(
                channels=dim_in,
                groups=groups,
                expansion=global_expansion
            )

            self.global_gate = GlobalGate(
                channels=dim_in,
                groups=groups,
                reduction=4
            )

            self.fuse_proj = nn.Sequential(
                nn.Conv2d(dim_in, dim_in, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(get_valid_groups(dim_in, groups), dim_in),
                nn.SiLU()
            )
        else:
            self.global_proj = None
            self.global_block = None
            self.global_gate = None
            self.fuse_proj = None

        # -------------------------
        # Downsample
        # -------------------------
        if is_last:
            self.down = nn.Conv2d(dim_in, dim_out, kernel_size=3, padding=1)
        else:
            self.down = down_sample(dim_in, dim_out)

    def forward(self, x, t):
        # -------------------------
        # Local branch
        # -------------------------
        local_feat = self.local_block1(x, t)
        local_feat = self.local_block2(local_feat, t)

        local_feat = self.direction_refine(local_feat)

        # -------------------------
        # Global branch + fusion
        # -------------------------
        if self.use_global_branch:
            global_feat = self.global_proj(x)
            global_feat = self.global_block(global_feat)

            gate = self.global_gate(global_feat)

            fused = local_feat * (1.0 + gate)
            fused = self.fuse_proj(fused)
            fused = fused + local_feat
        else:
            # Local-only ablation without the global branch.
            fused = local_feat

        skip = fused
        x_next = self.down(fused)

        return x_next, skip


# ----------------------------
# U-Net
# Default ablation configuration:
#   - Global-context branch disabled
#   - Directional convolution disabled
# ----------------------------
class Unet(nn.Module):
    def __init__(
        self,
        dim,
        image_size,
        mask_channels=1,
        input_img_channels=1,
        init_dim=None,
        dim_mult=(1, 2, 4, 8),
        self_condition=False,
        resnet_block_groups=4,
        condition_mode="none",
        direction_kernel_sizes=(3, 5),

        use_direction_in_stages=(True, True, True, True),

        global_expansion=2,

        use_global_branch=True,

        use_mid_global=True,
    ):
        super().__init__()

        if condition_mode not in {"none", "concat"}:
            raise ValueError("condition_mode must be 'none' or 'concat'")

        if len(use_direction_in_stages) != len(dim_mult):
            raise ValueError(
                "len(use_direction_in_stages) must equal len(dim_mult)"
            )

        self.image_size = image_size
        self.mask_channels = mask_channels
        self.self_condition = self_condition
        self.input_img_channels = input_img_channels
        self.condition_mode = condition_mode
        self.use_global_branch = use_global_branch
        self.use_mid_global = use_mid_global

        init_dim = default(init_dim, dim)

        # -------------------------
        # Input channels
        # -------------------------
        in_channels = mask_channels

        if self_condition:
            in_channels += mask_channels

        if condition_mode == "concat":
            in_channels += input_img_channels

        # -------------------------
        # Initial convolution
        # -------------------------
        self.init_conv = nn.Conv2d(
            in_channels,
            init_dim,
            kernel_size=7,
            padding=3
        )

        # dims example:
        # dim=64, dim_mult=(1,2,4,8)
        # dims = [64, 64, 128, 256, 512]
        dims = [init_dim, *map(lambda m: dim * m, dim_mult)]
        in_out = list(zip(dims[:-1], dims[1:]))

        # -------------------------
        # Time embedding
        # -------------------------
        time_dim = dim * 4

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        # MeanFlow conditions on interval endpoints r and t.
        # A single time value remains compatible with standard time-conditioned U-Nets.
        self.rt_mlp = nn.Sequential(
            nn.Linear(time_dim * 2, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        # -------------------------
        # Encoder
        # -------------------------
        self.downs = nn.ModuleList()

        for i, (dim_in, dim_out) in enumerate(in_out):
            is_last = i == len(in_out) - 1

            self.downs.append(
                LocalGlobalEncoderStage(
                    dim_in=dim_in,
                    dim_out=dim_out,
                    time_emb_dim=time_dim,
                    groups=resnet_block_groups,
                    use_directional_refine=use_direction_in_stages[i],
                    direction_kernel_sizes=direction_kernel_sizes,
                    global_expansion=global_expansion,
                    is_last=is_last,
                    use_global_branch=use_global_branch,
                )
            )

        # -------------------------
        # Bottleneck
        # -------------------------
        mid_dim = dims[-1]

        self.mid_block1 = ResnetBlock(
            mid_dim,
            mid_dim,
            time_emb_dim=time_dim,
            groups=resnet_block_groups
        )

        if use_mid_global:
            self.mid_global = LargeKernelGlobalBlock(
                mid_dim,
                groups=resnet_block_groups,
                expansion=global_expansion
            )
        else:
            # Bottleneck ablation without global-context modeling.
            self.mid_global = nn.Identity()

        self.mid_block2 = ResnetBlock(
            mid_dim,
            mid_dim,
            time_emb_dim=time_dim,
            groups=resnet_block_groups
        )

        # -------------------------
        # Decoder
        # -------------------------
        block = partial(ResnetBlock, groups=resnet_block_groups)

        self.ups = nn.ModuleList()

        for i, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = i == len(in_out) - 1

            self.ups.append(
                nn.ModuleList(
                    [
                        block(
                            dim_out + dim_in,
                            dim_out,
                            time_emb_dim=time_dim
                        ),
                        block(
                            dim_out,
                            dim_out,
                            time_emb_dim=time_dim
                        ),
                        nn.Conv2d(
                            dim_out,
                            dim_in,
                            kernel_size=3,
                            padding=1
                        )
                        if is_last
                        else up_sample(dim_out, dim_in),
                    ]
                )
            )

        # -------------------------
        # Final layers
        # -------------------------
        self.final_res_block = block(
            init_dim * 2,
            dim,
            time_emb_dim=time_dim
        )

        self.final_conv = nn.Conv2d(
            dim,
            mask_channels,
            kernel_size=1
        )

    def forward(self, x, time, time_end=None, cond=None, x_self_cond=None):
        """
        Args:
            x:
                Input image or feature map in mask space.
                shape: [B, mask_channels, H, W]

            time:
                Time variable for standard diffusion,
                or the interval start time r for MeanFlow.

            time_end:
                Interval end time t for MeanFlow.
                If ``None``, the model falls back to single-time conditioning.

            cond:
                Condition image.
                Used only when ``condition_mode='concat'``.

            x_self_cond:
                Optional self-conditioning input.
                Used only when ``self_condition=True``.
        """

        # -------------------------
        # Self-conditioning
        # -------------------------
        if self.self_condition:
            x_self_cond = default(
                x_self_cond,
                lambda: torch.zeros_like(x)
            )
            x = torch.cat((x_self_cond, x), dim=1)

        # -------------------------
        # Condition concat
        # -------------------------
        if self.condition_mode == "concat":
            if cond is None:
                raise ValueError(
                    "cond must be provided when condition_mode='concat'"
                )
            x = torch.cat((x, cond), dim=1)

        # -------------------------
        # Initial convolution
        # -------------------------
        x = self.init_conv(x)
        residual = x.clone()

        # -------------------------
        # Time embedding
        # -------------------------
        if time_end is None:
            t = self.time_mlp(time)
        else:
            r_emb = self.time_mlp(time)
            t_emb = self.time_mlp(time_end)
            t = self.rt_mlp(torch.cat((r_emb, t_emb), dim=-1))

        # -------------------------
        # Encoder
        # -------------------------
        skips = []

        for stage in self.downs:
            x, skip = stage(x, t)
            skips.append(skip)

        # -------------------------
        # Bottleneck
        # -------------------------
        x = self.mid_block1(x, t)
        x = self.mid_global(x)
        x = self.mid_block2(x, t)

        # -------------------------
        # Decoder
        # -------------------------
        for block1, block2, up in self.ups:
            skip = skips.pop()

            x = torch.cat((x, skip), dim=1)
            x = block1(x, t)
            x = block2(x, t)
            x = up(x)

        # -------------------------
        # Final
        # -------------------------
        x = torch.cat((x, residual), dim=1)
        x = self.final_res_block(x, t)

        return self.final_conv(x)