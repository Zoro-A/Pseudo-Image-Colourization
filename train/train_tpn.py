"""
train_tpn.py

Train Text-to-Palette Network (TPN) exactly following the uploaded paper:

- Loss:
    L_G = generator_adversarial_loss + lambda_H * Huber(palette_pred, palette_gt) + lambda_KL * KL(mu, logvar)
    L_D = BCE(D(real),1) + BCE(D(fake),0)

- Hyperparameters (from paper):
    - Adam lr = 2e-4, betas=(0.5, 0.999)
    - epochs = 500
    - lambda_H = 100
    - lambda_KL = 0.5
    - Huber delta = 1.0

Usage:
    python train_tpn.py --pat_path data/PAT.csv --glove_path glove.6B.300d.txt --outdir checkpoints/tpn
"""

import os
import argparse
import time
import math
import json
import torch
from torch.utils.data import DataLoader
from torch import optim
from models.tpn import TPN_Generator, TPN_Discriminator
from data.data_loaders import PATDataset, SimpleTokenizer, pat_collate_fn, build_embedding_matrix
from utils.losses import HuberLoss, kl_loss, discriminator_loss, generator_loss
from utils.color_utils import ciede2000  # for eval if desired

PAPER_LOCAL_PATH = "/mnt/data/Dip Research paper 2.0.pdf"  # local uploaded paper for provenance

def save_checkpoint(state, outdir, name):
    os.makedirs(outdir, exist_ok=True)
    torch.save(state, os.path.join(outdir, name))

def sample_and_save_palettes(netG, tokenizer, device, texts, outdir, prefix="sample"):
    """
    Generate palettes for a list of texts and write numeric palettes to JSON for quick inspection.
    """
    netG.eval()
    os.makedirs(outdir, exist_ok=True)
    results = []
    with torch.no_grad():
        for t in texts:
            ids = torch.LongTensor([tokenizer.encode(t)]).to(device)
            lengths = torch.LongTensor([ids.size(1)]).to(device)
            palettes, mu, logvar = netG(ids, lengths)
            # palettes in Lab space. Convert to cpu lists
            pal = palettes[0].cpu().numpy().tolist()
            results.append({"text": t, "palettes": pal})
    # save json
    with open(os.path.join(outdir, f"{prefix}_palettes.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    netG.train()

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # load PAT dataset & tokenizer
    # build tokenizer from PAT texts (paper built PAT earlier; we assume your PAT file exists)
    print("Loading PAT dataset:", args.pat_path)
    # first pass: collect texts to build vocab
    texts = []
    with open(args.pat_path, newline='', encoding='utf-8') as f:
        import csv
        reader = csv.DictReader(f)
        for row in reader:
            text = row.get("text") or row.get("caption") or row.get("phrase")
            if text:
                texts.append(text)
    tokenizer = SimpleTokenizer()
    tokenizer.build_vocab(texts, min_freq=1)
    print("Vocab size:", len(tokenizer.stoi))

    # build embedding matrix from GloVe
    emb_matrix = build_embedding_matrix(args.glove_path, tokenizer, embed_dim=300)

    dataset = PATDataset(args.pat_path, tokenizer=tokenizer)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=pat_collate_fn, num_workers=4, pin_memory=True)

    netG = TPN_Generator(vocab_size=len(tokenizer.stoi), embedding_matrix=emb_matrix, train_embed=False).to(device)
    netD = TPN_Discriminator().to(device)

    netG.apply(lambda m: None)  # weights already init inside classes; leave as is if implemented
    netD.apply(lambda m: None)

    optG = optim.Adam(netG.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optD = optim.Adam(netD.parameters(), lr=args.lr, betas=(0.5, 0.999))

    huber = HuberLoss(delta=1.0)

    lambda_H = 100.0
    lambda_KL = 0.5

    start_epoch = 0
    global_step = 0

    # optionally resume
    if args.resume_checkpoint:
        ck = torch.load(args.resume_checkpoint, map_location=device)
        netG.load_state_dict(ck["netG"])
        netD.load_state_dict(ck["netD"])
        optG.load_state_dict(ck["optG"])
        optD.load_state_dict(ck["optD"])
        start_epoch = ck.get("epoch", 0) + 1
        print("Resumed from", args.resume_checkpoint, "at epoch", start_epoch)

    sample_texts = ["sunset over the ocean", "vintage poster with bright cyan and magenta", "moody forest"]  # quick demo samples

    print("Starting training for {} epochs".format(args.epochs))
    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        for i, (padded_ids, lengths, mask, palettes_gt) in enumerate(dataloader):
            padded_ids = padded_ids.to(device)
            lengths = lengths.to(device)
            mask = mask.to(device)
            palettes_gt = palettes_gt.to(device)  # [B,5,3] Lab

            # ------------------
            # Train Discriminator D0
            # ------------------
            netD.zero_grad()
            # real: we need conditioning vector from encoder pooled representation (use netG.encoder -> CA.mu)
            # To get mu, call netG.encoder + netG.ca.fc_mu on pooled hidden
            # But netG.forward also returns mu,logvar; we'll call netG.encoder to get h
            enc_outputs, enc_hidden = netG.encoder(padded_ids, lengths)
            # compute mu directly
            mu = netG.ca.fc_mu(enc_hidden)  # [B,COND_DIM]
            # real logits
            real_logits = netD(mu, palettes_gt)
            # fake palette from generator (sampled c_hat inside generator)
            palettes_fake, mu_fake, logvar_fake = netG(padded_ids, lengths)  # palettes_fake [B,5,3]
            fake_logits = netD(mu, palettes_fake.detach())
            lossD = discriminator_loss(real_logits, fake_logits)
            lossD.backward()
            optD.step()

            # ------------------
            # Train Generator G0
            # ------------------
            netG.zero_grad()
            # recompute fake logits (generator update)
            palettes_fake, mu_fake, logvar_fake = netG(padded_ids, lengths)
            fake_logits_forG = netD(mu, palettes_fake)
            adv_loss = generator_loss(fake_logits_forG)
            huber_loss = huber(palettes_fake, palettes_gt)
            kl = kl_loss(mu_fake, logvar_fake)
            lossG = adv_loss + lambda_H * huber_loss + lambda_KL * kl
            lossG.backward()
            optG.step()

            global_step += 1

            if (i + 1) % args.log_interval == 0:
                print(f"[Epoch {epoch}/{args.epochs}] Step {i+1}/{len(dataloader)} | lossD {lossD.item():.4f} | lossG {lossG.item():.4f} (adv {adv_loss.item():.4f}, huber {huber_loss.item():.4f}, kl {kl.item():.4f})")

        # epoch end
        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch} finished in {epoch_time:.1f}s")

        # save checkpoint
        ckname = f"tpn_epoch_{epoch:04d}.pth"
        save_checkpoint({
            "epoch": epoch,
            "netG": netG.state_dict(),
            "netD": netD.state_dict(),
            "optG": optG.state_dict(),
            "optD": optD.state_dict(),
        }, args.outdir, ckname)

        # sample some palettes and save them to outdir
        sample_and_save_palettes(netG, tokenizer, device, sample_texts, args.outdir, prefix=f"epoch{epoch}")

    print("Training complete. Checkpoints in:", args.outdir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pat_path", type=str, required=True, help="Path to PAT CSV/JSONL file")
    parser.add_argument("--glove_path", type=str, required=True, help="Path to GloVe 300-d txt file")
    parser.add_argument("--outdir", type=str, default="checkpoints/tpn", help="Checkpoint directory")
    parser.add_argument("--epochs", type=int, default=500, help="Epochs (paper uses 500)")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate (Adam)")
    parser.add_argument("--log_interval", type=int, default=100, help="Print every N steps")
    parser.add_argument("--resume_checkpoint", type=str, default=None, help="Path to checkpoint to resume")
    args = parser.parse_args()
    train(args)
