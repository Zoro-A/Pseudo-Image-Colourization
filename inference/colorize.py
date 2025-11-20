"""
colorize.py
Inference script for the Palette-Conditioned Colorization Network (PCN).

Given:
    --checkpoint path/to/pcn_epoch_xxx.pth
    --image grayscale_input.jpg
    --palette palette_lab.npy

Outputs:
    - colorized.png
"""

import os
import argparse
import numpy as np
import torch
from PIL import Image

from models.pcn import UNetGenerator
from utils.color_utils import rgb_to_lab, lab_to_rgb, normalize_L, normalize_ab

def load_grayscale_L(image_path):
    """
    Load RGB, convert to Lab, return L_norm & original size.
    """
    img = Image.open(image_path).convert("RGB")
    img = np.array(img)
    lab = rgb_to_lab(img)
    L = lab[:,:,0]        # [0..100]
    L_norm = normalize_L(L)  # [-1..1]
    L_norm = torch.FloatTensor(L_norm).unsqueeze(0).unsqueeze(0)   # [1,1,H,W]
    return L_norm, img.shape[:2]

def prepare_palette(palette_path):
    """
    Load 5x3 Lab palette and normalize ab to [-1,1].
    L unused in PCN conditioning; only ab channels drive color.
    """
    pal = np.load(palette_path)           # shape (5,3)
    pal_ab = pal[:,1:3]                   # take a,b only
    pal_ab_norm = normalize_ab(pal_ab)    # [-1,1]
    pal_ab_norm = torch.FloatTensor(pal_ab_norm.flatten())   # 10 dims
    return pal_ab_norm.unsqueeze(0)       # [1,10]

def load_pcn(checkpoint_path):
    net = UNetGenerator(
        in_channels=1,
        out_channels=2,
        base_channels=64,
        palette_dim=15,  # fixed per paper (5 colors * 3 channels)
    )
    ck = torch.load(checkpoint_path, map_location="cpu")
    net.load_state_dict(ck["netG"])
    net.eval()
    return net

def main(args):
    # Load L channel
    L_norm, (H, W) = load_grayscale_L(args.image)
    # Load palette
    palette = np.load(args.palette)   # 5x3 Lab
    pal_t = torch.FloatTensor(palette.reshape(1,15))  # flatten Lab

    # Load PCN
    netG = load_pcn(args.checkpoint)

    # Run inference
    with torch.no_grad():
        ab_pred = netG(L_norm, pal_t)     # [1,2,H,W]
        ab_pred = ab_pred[0].cpu().numpy()

    # Denormalize Lab
    L = (L_norm[0,0].numpy() + 1.0) * 50.0           # [0..100]
    ab = ab_pred * 128.0                             # undo normalization
    lab = np.stack([L, ab[0], ab[1]], axis=-1)       # H,W,3

    # Convert back to RGB
    rgb = lab_to_rgb(lab)
    Image.fromarray(rgb).save(args.out)

    print("Saved:", args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--palette", type=str, required=True)
    parser.add_argument("--out", type=str, default="colorized.png")
    args = parser.parse_args()
    main(args)
