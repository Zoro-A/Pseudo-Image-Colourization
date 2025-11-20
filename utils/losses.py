"""
losses.py
Implements the loss terms described in the paper:

 - Smooth L1 (Huber) loss for Palette (TPN) and ab channels (PCN)
   The paper uses δ = 1 for palette Huber loss and λ_H = 100 (TPN)
   and λ_H = 10 for PCN.

 - KL divergence for Conditioning Augmentation (TPN)
   KL(mu, logvar) = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))

 - cGAN losses for Generator and Discriminator:
    Generator: minimize BCE(D(fake), 1)
    Discriminator: minimize BCE(D(real), 1) + BCE(D(fake), 0)

This matches the paper’s Eq. (6), Eq. (9), and loss formulations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------
# Huber (Smooth L1) loss with custom delta
# ---------------------------------------------------------------------
class HuberLoss(nn.Module):
    def __init__(self, delta=1.0, reduction='mean'):
        super().__init__()
        self.delta = delta
        self.reduction = reduction

    def forward(self, pred, target):
        diff = torch.abs(pred - target)
        mask = diff < self.delta
        loss = torch.where(mask,
                           0.5 * diff ** 2,
                           self.delta * (diff - 0.5 * self.delta))
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


# ---------------------------------------------------------------------
# KL divergence for Conditioning Augmentation
# ---------------------------------------------------------------------
def kl_loss(mu, logvar):
    """
    Computes KL divergence between N(mu, sigma^2) and N(0,1)
    logvar is log(sigma^2)
    """
    return -0.5 * torch.mean(1 + logvar - mu.pow(2) - torch.exp(logvar))


# ---------------------------------------------------------------------
# cGAN loss functions
# ---------------------------------------------------------------------
bce = nn.BCEWithLogitsLoss()

def discriminator_loss(real_logits, fake_logits):
    """
    D loss = BCE(real_logits, 1) + BCE(fake_logits, 0)
    """
    real_labels = torch.ones_like(real_logits)
    fake_labels = torch.zeros_like(fake_logits)
    loss_real = bce(real_logits, real_labels)
    loss_fake = bce(fake_logits, fake_labels)
    return loss_real + loss_fake


def generator_loss(fake_logits):
    """
    G loss = BCE(fake_logits, 1)
    """
    real_labels = torch.ones_like(fake_logits)
    return bce(fake_logits, real_labels)
