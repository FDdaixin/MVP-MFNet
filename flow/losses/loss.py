import torch
import torch.nn as nn
import torch.nn.functional as F

from .soft_skeleton import SoftSkeletonize


def soft_dice(y_true, y_pred, smooth=1.0):
    """
    y_true: [B, 1, H, W], 0/1
    y_pred: [B, 1, H, W], probability in [0,1]
    """
    intersection = torch.sum(y_true * y_pred)
    coeff = (2.0 * intersection + smooth) / (
        torch.sum(y_true) + torch.sum(y_pred) + smooth
    )
    return 1.0 - coeff


class improved_soft_dice_cldice_prob(nn.Module):
    """
    Loss for probability maps or continuous masks rather than logits.
    """
    def __init__(self, alpha=0.5, beta=0.2, gamma=1.0, smooth=1.0, eps=1e-6):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth
        self.eps = eps

        self.soft_skeletonize = SoftSkeletonize(num_iter=10)

    def forward(self, y_true, y_prob):
        # Clamp probabilities for numerical stability.
        y_prob = torch.clamp(y_prob, self.eps, 1.0 - self.eps)

        # Region-overlap term.
        dice = soft_dice(y_true, y_prob, smooth=self.smooth)

        # Topology-preserving term.
        skel_pred = self.soft_skeletonize(y_prob)
        skel_true = self.soft_skeletonize(y_true)

        tprec = (torch.sum(skel_pred * y_true) + self.smooth) / (
            torch.sum(skel_pred) + self.smooth
        )
        tsens = (torch.sum(skel_true * y_prob) + self.smooth) / (
            torch.sum(skel_true) + self.smooth
        )
        cl_dice = 1.0 - 2.0 * (tprec * tsens) / (tprec + tsens + 1e-7)

        return self.alpha * dice + self.beta * cl_dice