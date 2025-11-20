"""
generate_palette.py
Inference script for the Text-to-Palette Network (TPN).

Given:
    --checkpoint path/to/tpn_epoch_xxxx.pth
    --text "your description"

Outputs:
    - palette_lab.npy  (5x3 Lab palette)
    - palette_rgb.png  (visual block of 5 colors)
"""

import os
import argparse
import numpy as np
import torch
from PIL import Image

from models.tpn import TPN_Generator
from data.data_loaders import SimpleTokenizer, build_embedding_matrix
from utils.color_utils import lab_to_rgb

def visualize_palette(palette_lab, out_path):
    """
    palette_lab: (5,3)
    Creates a 5-color horizontal block image.
    """
    # Convert each Lab to RGB
    blocks = []
    for i in range(5):
        lab = palette_lab[i].reshape(1,1,3)
        rgb = lab_to_rgb(lab)
        block = np.ones((100, 100, 3), dtype=np.uint8) * rgb
        blocks.append(block)

    final = np.concatenate(blocks, axis=1)
    Image.fromarray(final).save(out_path)

def load_tpn(checkpoint_path, tokenizer, glove_path):
    """
    Constructs TPN_Generator with identical dimensions as training:
    - vocab matches tokenizer
    - emb layer reloaded with pretrained embedding matrix
    """
    emb_matrix = build_embedding_matrix(glove_path, tokenizer, embed_dim=300)
    netG = TPN_Generator(
        vocab_size=len(tokenizer.stoi),
        embedding_matrix=emb_matrix,
        train_embed=False
    )
    ck = torch.load(checkpoint_path, map_location="cpu")
    netG.load_state_dict(ck["netG"])
    netG.eval()
    return netG

def main(args):
    # Build small tokenizer from a vocabulary file created during PAT training
    # If you saved vocab.json during training, load it here.
    if args.vocab_json is None:
        raise ValueError("You MUST provide vocab_json saved during TPN training.")
    import json
    tok = SimpleTokenizer()
    tok.stoi = json.load(open(args.vocab_json))
    tok.itos = {i:s for s,i in tok.stoi.items()}

    # Load model
    netG = load_tpn(args.checkpoint, tok, args.glove)

    # Encode user text
    text_ids = torch.LongTensor([tok.encode(args.text)])
    lengths = torch.LongTensor([len(text_ids[0])])

    with torch.no_grad():
        palettes, mu, logvar = netG(text_ids, lengths)   # [1,5,3]
        palette_lab = palettes[0].cpu().numpy()          # numpy (5x3)

    # Save palette (Lab)
    os.makedirs(args.outdir, exist_ok=True)
    np.save(os.path.join(args.outdir, "palette_lab.npy"), palette_lab)

    # Save visualization
    visualize_palette(palette_lab, os.path.join(args.outdir, "palette_rgb.png"))

    print("\nGenerated Palette (Lab):")
    print(palette_lab)
    print("\nSaved palette_lab.npy and palette_rgb.png to:", args.outdir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--glove", type=str, required=True)
    parser.add_argument("--vocab_json", type=str, required=True)
    parser.add_argument("--outdir", type=str, default="inference_output")
    args = parser.parse_args()
    main(args)
