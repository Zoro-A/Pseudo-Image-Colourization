"""
color_utils.py

This file includes:
 - Lab ↔ RGB conversion (needed for visualization & saving outputs)
 - CIEDE2000 function (paper uses it to measure palette diversity)
 - Color Thief–style palette extraction (5-color dominant palette)
 - Normalization helpers for L and ab channels in Lab space

The paper uses Lab throughout, with palettes expressed as Lab triplets.
"""

import numpy as np
from skimage import color
from colorthief import ColorThief
import torch

# ---------------------------------------------------------------
# Lab <-> RGB conversions
# ---------------------------------------------------------------
def rgb_to_lab(rgb_img):
    """
    rgb_img: numpy array [H,W,3] in range [0,255]
    returns Lab image in range:
      L: [0,100]
      a,b: [-128,127]
    """
    rgb_norm = rgb_img.astype(np.float32) / 255.0
    lab = color.rgb2lab(rgb_norm)
    return lab


def lab_to_rgb(lab_img):
    """
    lab_img: numpy array [H,W,3]
    returns RGB uint8 [H,W,3]
    """
    rgb = color.lab2rgb(lab_img)
    rgb = np.clip(rgb * 255, 0, 255).astype(np.uint8)
    return rgb


# ---------------------------------------------------------------
# Color Thief 5-color palette extractor
# ---------------------------------------------------------------
def extract_palette_from_image(path, num_colors=5):
    """
    Returns dominant colors in RGB, shape [5,3].
    Then convert them to Lab, because the paper trains PCN on Lab.
    """
    ct = ColorThief(path)
    palette_rgb = ct.get_palette(color_count=num_colors)
    palette_rgb = np.array(palette_rgb, dtype=np.float32)  # [5,3]
    # convert each to Lab
    palette_lab = []
    for r,g,b in palette_rgb:
        lab = color.rgb2lab(np.array([[[r/255., g/255., b/255.]]]))
        palette_lab.append(lab[0,0])
    return np.array(palette_lab, dtype=np.float32)  # [5,3]


# ---------------------------------------------------------------
# CIEDE2000 implementation
# ---------------------------------------------------------------
# Adapted from publicly known reference implementation.
def ciede2000(lab1, lab2):
    """
    lab1, lab2: numpy arrays [...,3] in Lab space
    returns CIEDE2000 distance
    """
    L1, a1, b1 = lab1[...,0], lab1[...,1], lab1[...,2]
    L2, a2, b2 = lab2[...,0], lab2[...,1], lab2[...,2]

    # mean L
    L_ = (L1 + L2) / 2.

    C1 = np.sqrt(a1**2 + b1**2)
    C2 = np.sqrt(a2**2 + b2**2)
    C_ = (C1 + C2) / 2.

    G = 0.5 * (1 - np.sqrt((C_**7) / (C_**7 + 25**7)))
    a1p = a1 * (1 + G)
    a2p = a2 * (1 + G)
    C1p = np.sqrt(a1p**2 + b1**2)
    C2p = np.sqrt(a2p**2 + b2**2)
    C_p = (C1p + C2p) / 2.

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360

    H_p = np.where(np.abs(h1p - h2p) > 180,
                   (h1p + h2p + 360) / 2.,
                   (h1p + h2p) / 2.)

    T = (1
         - 0.17 * np.cos(np.radians(H_p - 30))
         + 0.24 * np.cos(np.radians(2 * H_p))
         + 0.32 * np.cos(np.radians(3 * H_p + 6))
         - 0.20 * np.cos(np.radians(4 * H_p - 63)))

    dhp = h2p - h1p
    dhp = np.where(dhp > 180, dhp - 360, dhp)
    dhp = np.where(dhp < -180, dhp + 360, dhp)
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp / 2.))

    dLp = L2 - L1
    dCp = C2p - C1p

    S_L = 1 + (0.015 * ((L_ - 50)**2)) / np.sqrt(20 + (L_ - 50)**2)
    S_C = 1 + 0.045 * C_p
    S_H = 1 + 0.015 * C_p * T

    R_T = -2 * np.sqrt((C_p**7) / (C_p**7 + 25**7)) * \
        np.sin(np.radians(60 * np.exp(-(((H_p - 275)/25)**2))))

    deltaE = np.sqrt(
        (dLp / S_L)**2 +
        (dCp / S_C)**2 +
        (dHp / S_H)**2 +
        R_T * (dCp / S_C) * (dHp / S_H)
    )

    return deltaE


# ---------------------------------------------------------------
# Torch helpers for training
# ---------------------------------------------------------------
def normalize_L(L):
    """
    L is [0,100]; normalize to [-1,1]
    """
    return (L / 50.0) - 1.0


def denormalize_L(L_norm):
    """
    inverse of normalize_L
    """
    return (L_norm + 1.0) * 50.0


def normalize_ab(ab):
    """
    a,b in [-128,127] → normalize to [-1,1]
    """
    return ab / 128.0


def denormalize_ab(ab_norm):
    return ab_norm * 128.0
