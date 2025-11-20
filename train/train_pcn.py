"""
train_pcn.py

Train Palette-Conditioned Colorization Network (PCN) exactly following the uploaded paper:

- Loss:
    L_G = generator_adversarial_loss + lambda_H * Huber(ab_pred, ab_gt)
    L_D = BCE(D(real),1) + BCE(D(fake),0)

- Hyperparameters (from paper):
    - Adam lr = 2e-4, betas=(0.5, 0.999)
    - epochs = 100
    - lambda_H = 10
    - Huber delta = 1.0

Usage:
    python train_pcn.py --data_root data/CUB --outdir checkpoints/pcn --dataset cub
    or use --dataset imagenet and point --data_root to your ImageNet subset directory.
"""

import os
import argparse
import time
import torch
from torch.utils.data import DataLoader
from torch import optim
from models.pcn import UNetGenerator, PCN_Discriminator
from data.data_loaders import CUBDataset, ImageNetSubsetDataset, default_image_transforms
from utils.losses import HuberLoss, discriminator_loss, generator_loss
from utils.color_utils import lab_to_rgb  # for saving samples

PAPER_LOCAL_PATH = "/mnt/data/Dip Research paper 2.0.pdf"  # local uploaded paper for provenance

def save_checkpoint(state, outdir, name):
    os.makedirs(outdir, exist_ok=True)
    torch.save(state, os.path.join(outdir, name))

def save_sample_colorization(L_tensor, ab_pred, palette, outpath):
    """
    Convert predicted ab (normalized) and L back to RGB and save an image for visual inspection.
    L_tensor: [1,H,W] normalized to [-1,1]
    ab_pred: [2,H,W] normalized to ~[-1,1]
    palette: [5,3] Lab
    """
    import numpy as np
    # denormalize L: (L_norm + 1) * 50 => L in [0,100]
    L = (L_tensor.cpu().numpy() + 1.0) * 50.0  # [1,H,W]
    ab = ab_pred.cpu().numpy() * 128.0  # [2,H,W]
    lab = np.concatenate([L, ab], axis=0).transpose(1,2,0)  # H,W,3
    rgb = lab_to_rgb(lab)
    from PIL import Image
    Image.fromarray(rgb).save(outpath)

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # dataset selection
    transform = default_image_transforms(size=args.size)
    if args.dataset.lower() == "cub":
        dataset = CUBDataset(args.data_root, transform=transform)
    elif args.dataset.lower() == "imagenet":
        dataset = ImageNetSubsetDataset(args.data_root, transform=transform)
    else:
        raise ValueError("dataset must be 'cub' or 'imagenet'")

    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)

    netG = UNetGenerator(in_channels=1, out_channels=2, base_channels=64, palette_dim=15).to(device)
    netD = PCN_Discriminator(in_channels=3, palette_dim=15).to(device)

    optG = optim.Adam(netG.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optD = optim.Adam(netD.parameters(), lr=args.lr, betas=(0.5, 0.999))

    huber = HuberLoss(delta=1.0)
    lambda_H = 10.0

    start_epoch = 0
    if args.resume_checkpoint:
        ck = torch.load(args.resume_checkpoint, map_location=device)
        netG.load_state_dict(ck["netG"])
        netD.load_state_dict(ck["netD"])
        optG.load_state_dict(ck["optG"])
        optD.load_state_dict(ck["optD"])
        start_epoch = ck.get("epoch", 0) + 1
        print("Resumed from", args.resume_checkpoint, "at epoch", start_epoch)

    sample_idx = 0
    print("Starting PCN training for {} epochs".format(args.epochs))
    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        for i, (L_t, ab_t, palette, path) in enumerate(dataloader):
            L_t = L_t.to(device)        # [B,1,H,W], normalized L in [-1,1]
            ab_t = ab_t.to(device)      # [B,2,H,W], normalized ab in [-1,1]
            palette = palette.to(device)  # [B,5,3]

            # real lab image for discriminator: concatenate L and ab
            real_lab = torch.cat([L_t, ab_t], dim=1)  # [B,3,H,W]

            # ------------------
            # Train Discriminator D1
            # ------------------
            netD.zero_grad()
            # real logits
            real_logits = netD(real_lab, palette)
            # fake ab from generator
            ab_fake = netG(L_t, palette).detach()  # [B,2,H,W]
            fake_lab = torch.cat([L_t, ab_fake], dim=1)
            fake_logits = netD(fake_lab, palette)
            lossD = discriminator_loss(real_logits, fake_logits)
            lossD.backward()
            optD.step()

            # ------------------
            # Train Generator G1
            # ------------------
            netG.zero_grad()
            ab_fake = netG(L_t, palette)
            fake_lab = torch.cat([L_t, ab_fake], dim=1)
            fake_logits_forG = netD(fake_lab, palette)
            adv_loss = generator_loss(fake_logits_forG)
            huber_loss = huber(ab_fake, ab_t)
            lossG = adv_loss + lambda_H * huber_loss
            lossG.backward()
            optG.step()

            if (i + 1) % args.log_interval == 0:
                print(f"[Epoch {epoch}/{args.epochs}] Step {i+1}/{len(dataloader)} | lossD {lossD.item():.4f} | lossG {lossG.item():.4f} (adv {adv_loss.item():.4f}, huber {huber_loss.item():.4f})")

            # save a small visual sample occasionally
            if (i + 1) % args.sample_interval == 0 and args.sample_dir:
                os.makedirs(args.sample_dir, exist_ok=True)
                # save the first item in the batch
                save_sample_colorization(L_t[0:1], ab_fake[0:1], palette[0].cpu().numpy(), os.path.join(args.sample_dir, f"epoch{epoch}_iter{i+1}_sample{sample_idx}.png"))
                sample_idx += 1

        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch} finished in {epoch_time:.1f}s")

        # checkpoint
        ckname = f"pcn_epoch_{epoch:03d}.pth"
        save_checkpoint({
            "epoch": epoch,
            "netG": netG.state_dict(),
            "netD": netD.state_dict(),
            "optG": optG.state_dict(),
            "optD": optD.state_dict(),
        }, args.outdir, ckname)

    print("PCN training complete. Checkpoints in:", args.outdir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True, help="Path to dataset root (CUB or ImageNet subset)")
    parser.add_argument("--dataset", type=str, default="cub", help="cub or imagenet")
    parser.add_argument("--outdir", type=str, default="checkpoints/pcn", help="Checkpoint directory")
    parser.add_argument("--sample_dir", type=str, default="samples/pcn", help="Where to save sample images")
    parser.add_argument("--epochs", type=int, default=100, help="Epochs (paper uses 100)")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--size", type=int, default=256, help="Training image size (paper uses 256)")
    parser.add_argument("--log_interval", type=int, default=50, help="Print every N steps")
    parser.add_argument("--sample_interval", type=int, default=200, help="Save sample every N steps")
    parser.add_argument("--resume_checkpoint", type=str, default=None, help="Path to checkpoint to resume")
    args = parser.parse_args()
    train(args)
