# src/utils/losses.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    """
    Binary focal loss on logits.

    Args:
        alpha (float): class-balancing factor for positives (default 0.25).
        gamma (float): focusing parameter (default 2.0).
        reduction (str): 'none' | 'mean' | 'sum' (default 'mean').

    Inputs:
        logits:  (...,) raw scores (pre-sigmoid)
        targets: (...,) 0/1 labels

    Returns:
        scalar loss (if reduction!='none') or per-element loss.
    """
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = logits.reshape(-1)
        targets = targets.float().reshape(-1)

        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        pt = torch.where(targets == 1, p, 1 - p)

        alpha_t = torch.where(targets == 1, torch.tensor(self.alpha, device=logits.device, dtype=logits.dtype),
                                           torch.tensor(1.0 - self.alpha, device=logits.device, dtype=logits.dtype))
        loss = alpha_t * (1 - pt).pow(self.gamma) * bce

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss
