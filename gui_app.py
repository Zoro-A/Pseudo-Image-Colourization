"""
GUI Application for Deep Learning Colorization (TPN + PCN)

Features:
 - Enter text → Generate Palette (TPN)
 - Select grayscale image → Colorize (PCN)
 - Display 5-color palette + Colorized result
"""

import os
import tkinter as tk
from tkinter import filedialog
from tkinter import messagebox

import numpy as np
from PIL import Image, ImageTk
import torch

from models.tpn import TPN_Generator
from models.pcn import UNetGenerator

from data.data_loaders import SimpleTokenizer, build_embedding_matrix
from utils.color_utils import rgb_to_lab, lab_to_rgb, normalize_L, normalize_ab


# ------------------------------------------------------------
# Load TPN
# ------------------------------------------------------------
def load_tpn(ckpt, vocab_json, glove):
    import json
    tok = SimpleTokenizer()
    tok.stoi = json.load(open(vocab_json))
    tok.itos = {i:s for s,i in tok.stoi.items()}

    emb = build_embedding_matrix(glove, tok, 300)
    netG = TPN_Generator(len(tok.stoi), emb, train_embed=False)
    ck = torch.load(ckpt, map_location="cpu")
    netG.load_state_dict(ck["netG"])
    netG.eval()

    return netG, tok


# ------------------------------------------------------------
# Load PCN
# ------------------------------------------------------------
def load_pcn(ckpt):
    net = UNetGenerator(
        in_channels=1,
        out_channels=2,
        base_channels=64,
        palette_dim=15
    )
    ck = torch.load(ckpt, map_location="cpu")
    net.load_state_dict(ck["netG"])
    net.eval()
    return net


# ------------------------------------------------------------
# Tkinter GUI
# ------------------------------------------------------------
class ColorizationGUI:
    def __init__(self, master):
        self.master = master
        master.title("Deep Learning Image Colorization (TPN + PCN)")

        self.tpn = None
        self.pcn = None
        self.tokenizer = None

        self.palette_lab = None

        # -----------------------------------------------------
        # Layout
        # -----------------------------------------------------
        self.frame = tk.Frame(master)
        self.frame.pack(padx=20, pady=20)

        # TPN area ------------------------------------------------
        tk.Label(self.frame, text="Enter Description:").grid(row=0, column=0, sticky="w")
        self.text_input = tk.Entry(self.frame, width=50)
        self.text_input.grid(row=0, column=1, padx=10)

        self.btn_generate_palette = tk.Button(self.frame, text="Generate Palette", command=self.generate_palette)
        self.btn_generate_palette.grid(row=1, column=1, sticky="e")

        self.palette_canvas = tk.Canvas(self.frame, width=500, height=100, bg="white")
        self.palette_canvas.grid(row=2, column=0, columnspan=2, pady=10)

        # PCN area ------------------------------------------------
        self.btn_load_image = tk.Button(self.frame, text="Load Grayscale Image", command=self.load_image)
        self.btn_load_image.grid(row=3, column=0, pady=10)

        self.colorized_label = tk.Label(self.frame)
        self.colorized_label.grid(row=4, column=0, columnspan=2, pady=10)


        # Load model buttons -------------------------------------
        self.btn_load_tpn = tk.Button(self.frame, text="Load TPN Model", command=self.load_tpn_model)
        self.btn_load_tpn.grid(row=5, column=0, pady=5)

        self.btn_load_pcn = tk.Button(self.frame, text="Load PCN Model", command=self.load_pcn_model)
        self.btn_load_pcn.grid(row=5, column=1, pady=5)


    # ---------------------------------------------------------
    # Load TPN model
    # ---------------------------------------------------------
    def load_tpn_model(self):
        ckpt = filedialog.askopenfilename(title="Select TPN checkpoint")
        vocab_json = filedialog.askopenfilename(title="Select vocab.json")
        glove = filedialog.askopenfilename(title="Select GloVe file")

        self.tpn, self.tokenizer = load_tpn(ckpt, vocab_json, glove)
        messagebox.showinfo("TPN Loaded", "Text-to-Palette model loaded successfully.")


    # ---------------------------------------------------------
    # Load PCN model
    # ---------------------------------------------------------
    def load_pcn_model(self):
        ckpt = filedialog.askopenfilename(title="Select PCN checkpoint")
        self.pcn = load_pcn(ckpt)
        messagebox.showinfo("PCN Loaded", "Palette-Conditioned Colorization model loaded.")


    # ---------------------------------------------------------
    # Generate Palette
    # ---------------------------------------------------------
    def generate_palette(self):
        if not self.tpn:
            messagebox.showerror("Error", "Load TPN model first!")
            return

        text = self.text_input.get().strip()
        if text == "":
            messagebox.showerror("Error", "Enter a description first.")
            return

        ids = torch.LongTensor([self.tokenizer.encode(text)])
        lengths = torch.LongTensor([len(ids[0])])

        with torch.no_grad():
            pal, mu, logvar = self.tpn(ids, lengths)   # [1,5,3]
            pal = pal[0].cpu().numpy()

        self.palette_lab = pal
        self.draw_palette(pal)


    # ---------------------------------------------------------
    # Draw palette onto canvas
    # ---------------------------------------------------------
    def draw_palette(self, palette_lab):
        self.palette_canvas.delete("all")

        for i in range(5):
            lab = palette_lab[i].reshape(1,1,3)
            rgb = lab_to_rgb(lab)[0,0]       # get single pixel
            r,g,b = rgb.tolist()

            x0 = i * 100
            x1 = x0 + 100
            self.palette_canvas.create_rectangle(x0, 0, x1, 100, fill=f'#{int(r):02x}{int(g):02x}{int(b):02x}')


    # ---------------------------------------------------------
    # Load grayscale image & colorize
    # ---------------------------------------------------------
    def load_image(self):
        if not self.pcn:
            messagebox.showerror("Error", "Load PCN model first!")
            return

        if self.palette_lab is None:
            messagebox.showerror("Error", "Generate a palette first!")
            return

        path = filedialog.askopenfilename(title="Select grayscale image")
        if not path:
            return

        # Load and convert to Lab → L only
        img = Image.open(path).convert("RGB")
        img_np = np.array(img)
        lab = rgb_to_lab(img_np)
        L = lab[:,:,0]
        L_norm = normalize_L(L)
        L_norm = torch.FloatTensor(L_norm).unsqueeze(0).unsqueeze(0)

        # Flatten palette
        pal_flat = self.palette_lab.reshape(1, 15)
        pal_flat = torch.FloatTensor(pal_flat)

        # Run inference
        with torch.no_grad():
            ab_pred = self.pcn(L_norm, pal_flat)[0].cpu().numpy()

        L_denorm = (L_norm[0,0].numpy() + 1.0) * 50.0
        a = ab_pred[0] * 128.0
        b = ab_pred[1] * 128.0

        lab_final = np.stack([L_denorm, a, b], axis=-1)
        rgb = lab_to_rgb(lab_final)

        out = Image.fromarray(rgb)
        out_tk = ImageTk.PhotoImage(out.resize((400, 400)))

        self.colorized_label.configure(image=out_tk)
        self.colorized_label.image = out_tk  # keep reference


# ------------------------------------------------------------
# Run App
# ------------------------------------------------------------
if __name__ == "__main__":
    root = tk.Tk()
    gui = ColorizationGUI(root)
    root.mainloop()
