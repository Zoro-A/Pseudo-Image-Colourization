"""
data_loaders.py

Datasets and dataloaders for reproducing the paper pipeline:
 - PATDataset: text -> 5-color palettes (TPN training)
 - Tokenizer + GloVe loader for embeddings (GloVe 300d expected)
 - CUBDataset: image dataset for PCN (extract palettes from ground-truth images)
 - ImageNetSubsetDataset: same logic; user must provide ImageNet images path
 - Utilities: Lab preprocessing, L/ab normalization, collate_fn for TPN (masks/lengths)

Notes:
 - This file assumes utils/color_utils.py provides:
     - extract_palette_from_image(path, num_colors=5)
     - rgb_to_lab / lab_to_rgb / normalize_L / normalize_ab / denormalize_ab
 - ColorThief is used exactly as the paper does for extracting palettes during PCN training.
 - For PAT dataset: expects a CSV/JSON with fields (text, palette_hex_or_rgb).
 - The uploaded paper (for your project) is available at local path:
     /mnt/data/Dip Research paper 2.0.pdf
   (kept here for reproducibility/reference).
"""

import os
import json
import csv
import random
import numpy as np
from PIL import Image
from io import BytesIO
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torch.nn.utils.rnn import pad_sequence

# from your Part 2 utilities
from utils.color_utils import extract_palette_from_image, rgb_to_lab, normalize_L, normalize_ab

# --------------------------
# Tokenizer / GloVe loader
# --------------------------
class SimpleTokenizer:
    """
    Minimal tokenizer that builds vocab from training texts (PAT).
    Keeps special tokens: <pad>=0, <unk>=1
    Use build_vocab(texts) to create vocab, or pass an existing vocab dict.
    """
    def __init__(self, vocab=None, lower=True):
        self.lower = lower
        if vocab is not None:
            self.stoi = vocab
            self.itos = {i: s for s, i in vocab.items()}
        else:
            self.stoi = {"<pad>": 0, "<unk>": 1}
            self.itos = {0: "<pad>", 1: "<unk>"}

    def tokenize(self, text):
        if self.lower:
            text = text.lower()
        # simple whitespace + punctuation split (paper used basic tokenization)
        tokens = []
        token = ""
        for ch in text:
            if ch.isalnum() or ch == "'":
                token += ch
            else:
                if token:
                    tokens.append(token)
                    token = ""
                if ch.strip():
                    tokens.append(ch)
        if token:
            tokens.append(token)
        return tokens

    def build_vocab(self, texts, min_freq=1, max_size=None):
        freq = {}
        for t in texts:
            for tok in self.tokenize(t):
                freq[tok] = freq.get(tok, 0) + 1
        # sort by frequency
        items = sorted([(w,c) for w,c in freq.items() if c >= min_freq], key=lambda x: -x[1])
        if max_size:
            items = items[:max_size]
        idx = max(self.stoi.values())+1
        for w,_ in items:
            if w not in self.stoi:
                self.stoi[w] = idx
                self.itos[idx] = w
                idx += 1

    def encode(self, text):
        toks = self.tokenize(text)
        ids = [self.stoi.get(t, self.stoi["<unk>"]) for t in toks]
        return ids

    def decode(self, ids):
        return " ".join([self.itos.get(i, "<unk>") for i in ids])

# Load GloVe embeddings into an embedding matrix aligned with tokenizer.vocab
def build_embedding_matrix(glove_path, tokenizer, embed_dim=300):
    """
    glove_path: local path to glove.6B.300d.txt (or other glove file)
    tokenizer: SimpleTokenizer with built vocab
    returns: torch.FloatTensor [vocab_size, embed_dim]
    - tokens missing in GloVe initialized randomly (normal(0,0.1))
    """
    vocab = tokenizer.stoi
    vocab_size = max(vocab.values()) + 1
    emb_matrix = np.random.normal(scale=0.1, size=(vocab_size, embed_dim)).astype(np.float32)

    # read glove file line by line; if token in vocab, fill vector
    if not os.path.exists(glove_path):
        raise FileNotFoundError(f"GloVe file not found at {glove_path}. Please download GloVe 300d and point to it.")
    with open(glove_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            word = parts[0]
            vec = np.array(parts[1:], dtype=np.float32)
            if vec.shape[0] != embed_dim:
                continue
            if word in vocab:
                emb_matrix[vocab[word]] = vec
    # ensure pad token is zero vector
    emb_matrix[vocab["<pad>"]] = np.zeros(embed_dim, dtype=np.float32)
    return torch.from_numpy(emb_matrix)


# --------------------------
# PAT Dataset: text -> palette pairs
# --------------------------
class PATDataset(Dataset):
    """
    Expects a CSV or JSON lines file with columns:
      - text: descriptive phrase
      - palette: either JSON list of RGB tuples [[r,g,b], ...] or hex strings '#rrggbb' or Lab lists
    If palette in RGB or hex: code converts to Lab using color_utils.rgb_to_lab.
    """
    def __init__(self, path, tokenizer: SimpleTokenizer, transform=None, num_colors=5):
        super().__init__()
        self.path = path
        self.transform = transform
        self.tokenizer = tokenizer
        self.num_colors = num_colors
        self.examples = []  # list of (text, palette_lab: np.array shape [num_colors,3])
        self._load_file(path)

    def _parse_palette_value(self, val):
        # accept list-of-lists, hex strings, or stringified json
        if isinstance(val, list):
            arr = np.array(val, dtype=np.float32)
            if arr.shape[-1] == 3:
                # treat as RGB in 0-255 or Lab depending on assumed range: paper's PAT stored hex colors -> RGB
                # We'll assume RGB here (0..255)
                # convert each to Lab using rgb_to_lab helper on 1x1 images
                lab_colors = []
                for (r,g,b) in arr:
                    lab = rgb_to_lab(np.array([[[r,g,b]]], dtype=np.float32))[0,0]
                    lab_colors.append(lab)
                lab_colors = np.stack(lab_colors, axis=0)
                return lab_colors
        if isinstance(val, str):
            # maybe stringified JSON list like "[#ff0000, ...]" or hex CSV
            try:
                j = json.loads(val)
                if isinstance(j, list):
                    return self._parse_palette_value(j)
            except Exception:
                # try comma-separated hex
                parts = [p.strip() for p in val.split(",")]
                rgb_list = []
                for h in parts:
                    if h.startswith("#"):
                        hexcode = h.lstrip("#")
                        r = int(hexcode[0:2], 16)
                        g = int(hexcode[2:4], 16)
                        b = int(hexcode[4:6], 16)
                        rgb_list.append([r,g,b])
                if len(rgb_list) > 0:
                    return self._parse_palette_value(rgb_list)
        raise ValueError("Unsupported palette format in PAT dataset")

    def _load_file(self, path):
        _, ext = os.path.splitext(path)
        if ext.lower() in [".csv"]:
            with open(path, newline='', encoding='utf-8') as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    text = row.get("text") or row.get("caption") or row.get("phrase")
                    palette_raw = row.get("palette") or row.get("colors")
                    if not text or not palette_raw:
                        continue
                    try:
                        palette_lab = self._parse_palette_value(palette_raw)
                    except Exception as e:
                        # skip bad rows
                        continue
                    if palette_lab.shape[0] != self.num_colors:
                        # simple fix: either skip or pad/truncate (paper used 5-color palettes only)
                        if palette_lab.shape[0] > self.num_colors:
                            palette_lab = palette_lab[:self.num_colors]
                        else:
                            # pad with repeated last color
                            last = palette_lab[-1]
                            pads = np.tile(last[None], (self.num_colors - palette_lab.shape[0], 1))
                            palette_lab = np.concatenate([palette_lab, pads], axis=0)
                    self.examples.append((text, palette_lab))
        elif ext.lower() in [".json", ".jl"]:
            # assume each line is a JSON object
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                    except:
                        continue
                    text = obj.get("text") or obj.get("caption") or obj.get("phrase")
                    palette_raw = obj.get("palette") or obj.get("colors")
                    if not text or not palette_raw:
                        continue
                    try:
                        palette_lab = self._parse_palette_value(palette_raw)
                    except Exception:
                        continue
                    if palette_lab.shape[0] != self.num_colors:
                        if palette_lab.shape[0] > self.num_colors:
                            palette_lab = palette_lab[:self.num_colors]
                        else:
                            last = palette_lab[-1]
                            pads = np.tile(last[None], (self.num_colors - palette_lab.shape[0], 1))
                            palette_lab = np.concatenate([palette_lab, pads], axis=0)
                    self.examples.append((text, palette_lab))
        else:
            raise ValueError("Unsupported PAT file type. Use .csv or .jsonl")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        text, palette_lab = self.examples[idx]
        token_ids = torch.LongTensor(self.tokenizer.encode(text))
        # palette_lab: np.array [5,3] in Lab => convert to float tensor
        palette = torch.from_numpy(np.array(palette_lab, dtype=np.float32))  # [5,3]
        return token_ids, palette, text

# --------------------------
# Collate fn for PAT / TPN training
# --------------------------
def pat_collate_fn(batch):
    """
    Batch is list of (token_ids, palette, text)
    Returns:
      token_tensor: [B, T]
      lengths: [B]
      mask: [B, T] (bool)
      palettes: [B,5,3]
    """
    token_seqs = [item[0] for item in batch]
    palettes = torch.stack([item[1] for item in batch], dim=0)
    lengths = torch.LongTensor([s.size(0) for s in token_seqs])
    padded = pad_sequence(token_seqs, batch_first=True, padding_value=0)  # pad id 0
    maxlen = padded.size(1)
    device = palettes.device
    mask = (torch.arange(maxlen).unsqueeze(0) < lengths.unsqueeze(1)).to(torch.bool)
    return padded, lengths, mask, palettes

# --------------------------
# Image datasets for PCN
# --------------------------
def default_image_transforms(size=256):
    """
    Resize -> center crop -> convert to 3-channel RGB PIL -> return
    Paper uses fixed size training (256x256 typical for colorization)
    """
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),  # [C,H,W] in [0,1]
    ])


class CUBDataset(Dataset):
    """
    Wrapper for CUB-200-2011 images.
    Expects a directory of images.
    For each image return:
      - L channel tensor [1,H,W] normalized to [-1,1]
      - ab ground-truth tensor [2,H,W] normalized to ~[-1,1] (paper scales via 128)
      - palette: [5,3] Lab extracted from ground truth with ColorThief
    """
    def __init__(self, root_dir, transform=None, palette_extractor=extract_palette_from_image, num_colors=5):
        super().__init__()
        self.root_dir = root_dir
        self.transform = transform if transform is not None else default_image_transforms()
        self.palette_extractor = palette_extractor
        self.num_colors = num_colors
        # collect image file paths
        exts = [".jpg", ".jpeg", ".png"]
        self.paths = []
        for root, _, files in os.walk(root_dir):
            for f in files:
                if os.path.splitext(f)[1].lower() in exts:
                    self.paths.append(os.path.join(root, f))
        self.paths.sort()

    def __len__(self):
        return len(self.paths)

    def _image_to_lab_tensors(self, pil_img):
        # pil_img: PIL Image RGB
        img = np.array(pil_img.convert("RGB"), dtype=np.uint8)
        lab = rgb_to_lab(img)  # H,W,3 with L in [0,100], a,b in approx [-128,127]
        L = lab[..., 0:1]  # H,W,1
        ab = lab[..., 1:3]
        # normalize to tensors
        # convert to floats and normalize (paper uses L/50 -1, ab/128)
        L_norm = normalize_L(L)  # still H,W,1
        ab_norm = normalize_ab(ab)
        # to tensors CHW
        L_t = torch.from_numpy(L_norm.transpose(2,0,1).astype(np.float32)).float()
        ab_t = torch.from_numpy(ab_norm.transpose(2,0,1).astype(np.float32)).float()
        return L_t, ab_t

    def __getitem__(self, idx):
        path = self.paths[idx]
        pil = Image.open(path).convert("RGB")
        pil = transforms.ToPILImage()(self.transform(pil))
        # convert to lab tensors
        L_t, ab_t = self._image_to_lab_tensors(pil)
        # extract palette via ColorThief (paper uses external palette extractor)
        try:
            palette_lab = self.palette_extractor(path, num_colors=self.num_colors)
        except Exception:
            # fallback: compute palette from image pixels (random sampling)
            arr = np.array(pil)
            # simple fallback: sample k random pixels
            h,w,_ = arr.shape
            xs = np.random.randint(0,h,size=self.num_colors)
            ys = np.random.randint(0,w,size=self.num_colors)
            palette_rgb = arr[xs,ys,:]
            # convert to lab
            palette_lab = []
            for r,g,b in palette_rgb:
                lab = rgb_to_lab(np.array([[[r,g,b]]], dtype=np.float32))[0,0]
                palette_lab.append(lab)
            palette_lab = np.array(palette_lab, dtype=np.float32)
        palette = torch.from_numpy(palette_lab.astype(np.float32))
        return L_t, ab_t, palette, path


class ImageNetSubsetDataset(Dataset):
    """
    Same API as CUBDataset but points to an ImageNet images directory (subset).
    The paper used ImageNet (detection subset) for PCN training; you should
    prepare a folder of images similarly.
    """
    def __init__(self, root_dir, transform=None, palette_extractor=extract_palette_from_image, num_colors=5):
        super().__init__()
        self.root_dir = root_dir
        self.transform = transform if transform is not None else default_image_transforms()
        self.palette_extractor = palette_extractor
        self.num_colors = num_colors
        exts = [".jpg", ".jpeg", ".png"]
        self.paths = []
        for root, _, files in os.walk(root_dir):
            for f in files:
                if os.path.splitext(f)[1].lower() in exts:
                    self.paths.append(os.path.join(root, f))
        self.paths.sort()

    def __len__(self):
        return len(self.paths)

    def _image_to_lab_tensors(self, pil_img):
        img = np.array(pil_img.convert("RGB"), dtype=np.uint8)
        lab = rgb_to_lab(img)
        L = lab[..., 0:1]
        ab = lab[..., 1:3]
        L_norm = normalize_L(L)
        ab_norm = normalize_ab(ab)
        L_t = torch.from_numpy(L_norm.transpose(2,0,1).astype(np.float32)).float()
        ab_t = torch.from_numpy(ab_norm.transpose(2,0,1).astype(np.float32)).float()
        return L_t, ab_t

    def __getitem__(self, idx):
        path = self.paths[idx]
        pil = Image.open(path).convert("RGB")
        pil = transforms.ToPILImage()(self.transform(pil))
        L_t, ab_t = self._image_to_lab_tensors(pil)
        try:
            palette_lab = self.palette_extractor(path, num_colors=self.num_colors)
        except Exception:
            arr = np.array(pil)
            h,w,_ = arr.shape
            xs = np.random.randint(0,h,size=self.num_colors)
            ys = np.random.randint(0,w,size=self.num_colors)
            palette_rgb = arr[xs,ys,:]
            palette_lab = []
            for r,g,b in palette_rgb:
                lab = rgb_to_lab(np.array([[[r,g,b]]], dtype=np.float32))[0,0]
                palette_lab.append(lab)
            palette_lab = np.array(palette_lab, dtype=np.float32)
        palette = torch.from_numpy(palette_lab.astype(np.float32))
        return L_t, ab_t, palette, path

# --------------------------
# Small test / example usage
# --------------------------
if __name__ == "__main__":
    # local path to the uploaded paper (for your reference)
    PAPER_LOCAL_PATH = "/mnt/data/Dip Research paper 2.0.pdf"
    print("Paper local path (for reference):", PAPER_LOCAL_PATH)

    # Example building PAT dataset (assumes sample PAT.csv exists)
    # tokenizer build demo:
    sample_texts = ["sunset over ocean", "forest with moss and fog", "vibrant retro poster"]
    tok = SimpleTokenizer()
    tok.build_vocab(sample_texts)
    # build dummy PAT CSV for quick test if needed
    # loading glove requires glove file path; ensure glove.6B.300d.txt is available
    # dataset = PATDataset("data/PAT_sample.csv", tokenizer=tok)
    print("Token vocab size:", len(tok.stoi))
