"""
tpn.py
Text-to-Palette Network (TPN) implementation in PyTorch.

Implements:
 - Word embedding lookup (GloVe 300d expected)
 - GRU encoder over token embeddings
 - Conditioning Augmentation (reparameterization: mu, logvar -> sample)
 - Attention-based GRU decoder that outputs a sequence of 5 Lab colors (each 3-d)
 - Discriminator D0 for palette realism (cGAN)
 - Loss terms are computed externally (in training script) but helper functions provided.

References: the uploaded paper (Coloring with Words: Guiding Image Colorization Through Text-based Palette Generation)
All architecture choices follow the paper; small engineering defaults (hidden sizes, dropout)
are documented and easy to change.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

# ---- Engineering defaults (paper gives high-level architecture; sizes are set here) ----
EMBED_DIM = 300   # GloVe 300-d as in the paper
ENC_HIDDEN = 512  # GRU encoder hidden size (paper: not explicit; chosen reasonably)
COND_DIM = 256    # conditioning vector dimension (µ, σ produce COND_DIM)
DEC_HIDDEN = 512  # decoder GRU hidden size
PALETTE_COLORS = 5
PALETTE_DIM = PALETTE_COLORS * 3  # each color is Lab (L,a,b) -> paper outputs 3 dims per color

# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def weights_init_normal(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1 or classname.find('Linear') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0.0)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0.0)

# -----------------------------------------------------------------------------
# Encoder: token embeddings -> GRU -> hidden sequence
# -----------------------------------------------------------------------------
class TextEncoder(nn.Module):
    def __init__(self, vocab_size=None, embedding_matrix=None, train_embed=False):
        super().__init__()
        # If embedding_matrix provided (numpy array), use it; else create nn.Embedding
        if embedding_matrix is not None:
            emb_tensor = torch.tensor(embedding_matrix, dtype=torch.float32)
            self.embedding = nn.Embedding.from_pretrained(emb_tensor, freeze=not train_embed, padding_idx=0)
            assert emb_tensor.shape[1] == EMBED_DIM
        else:
            assert vocab_size is not None, "Provide vocab_size or embedding_matrix"
            self.embedding = nn.Embedding(vocab_size, EMBED_DIM, padding_idx=0)

        self.gru = nn.GRU(EMBED_DIM, ENC_HIDDEN, batch_first=True, bidirectional=True)
        # We'll reduce bidir hidden dim by linear where necessary

    def forward(self, token_ids, lengths):
        """
        token_ids: LongTensor [B, T]
        lengths: list or tensor lengths [B]
        returns:
          outputs: [B, T, 2*ENC_HIDDEN]
          hidden: [B, 2*ENC_HIDDEN] (concatenated last forward/back)
        """
        emb = self.embedding(token_ids)  # [B, T, EMBED_DIM]
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, h_n = self.gru(packed)
        out, _ = pad_packed_sequence(packed_out, batch_first=True)  # [B, T, 2*ENC_HIDDEN]
        # h_n: [num_layers*2, B, ENC_HIDDEN]; take last layer
        # concatenate forward/backwards
        h_n = h_n.view(2, -1, ENC_HIDDEN)  # [2, B, ENC_HIDDEN]
        h_cat = torch.cat([h_n[0], h_n[1]], dim=1)  # [B, 2*ENC_HIDDEN]
        return out, h_cat

# -----------------------------------------------------------------------------
# Conditioning Augmentation (paper: reparam trick producing c_hat)
# -----------------------------------------------------------------------------
class ConditioningAugmentation(nn.Module):
    def __init__(self, input_dim=2*ENC_HIDDEN, ca_dim=COND_DIM):
        super().__init__()
        self.fc_mu = nn.Linear(input_dim, ca_dim)
        self.fc_logvar = nn.Linear(input_dim, ca_dim)

    def forward(self, h):
        """
        h: [B, input_dim] - pooled encoder representation (paper uses mean pooling or final hidden)
        returns:
          c_hat: [B, ca_dim] sampled conditioning vector
          mu, logvar for KL loss
        """
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        c_hat = mu + eps * std
        return c_hat, mu, logvar

# -----------------------------------------------------------------------------
# Attention mechanism (simple additive attention)
# -----------------------------------------------------------------------------
class AdditiveAttention(nn.Module):
    def __init__(self, enc_dim=2*ENC_HIDDEN, dec_dim=DEC_HIDDEN, attn_dim=256):
        super().__init__()
        self.W_enc = nn.Linear(enc_dim, attn_dim, bias=False)
        self.W_dec = nn.Linear(dec_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, enc_outputs, dec_hidden, mask=None):
        # enc_outputs: [B, T, enc_dim]
        # dec_hidden: [B, dec_dim]
        enc_proj = self.W_enc(enc_outputs)  # [B, T, attn_dim]
        dec_proj = self.W_dec(dec_hidden).unsqueeze(1)  # [B, 1, attn_dim]
        scores = self.v(torch.tanh(enc_proj + dec_proj)).squeeze(-1)  # [B, T]
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)
        alpha = F.softmax(scores, dim=1)  # [B, T]
        context = torch.bmm(alpha.unsqueeze(1), enc_outputs).squeeze(1)  # [B, enc_dim]
        return context, alpha

# -----------------------------------------------------------------------------
# Decoder: attention + GRU that emits 5 Lab color vectors sequentially
# -----------------------------------------------------------------------------
class PaletteDecoder(nn.Module):
    def __init__(self, enc_dim=2*ENC_HIDDEN, cond_dim=COND_DIM, dec_hidden=DEC_HIDDEN,
                 colors=PALETTE_COLORS, color_dim=3):
        super().__init__()
        self.colors = colors
        self.color_dim = color_dim
        self.attn = AdditiveAttention(enc_dim=enc_dim, dec_dim=dec_hidden)
        # decoder input at each step: previous color (or start token) + conditioning vector
        # We'll project previous color into decoder input space
        self.prev_proj = nn.Linear(color_dim, dec_hidden)
        self.decoder_gru = nn.GRU(dec_hidden + cond_dim + enc_dim, dec_hidden, batch_first=True)
        self.out_fc = nn.Linear(dec_hidden, color_dim)

    def forward(self, enc_outputs, enc_mask, c_hat, teacher_forcing_colors=None):
        """
        enc_outputs: [B, T, enc_dim]
        enc_mask: [B, T] boolean mask where True=valid token
        c_hat: [B, cond_dim]
        teacher_forcing_colors: optional [B, colors, 3] (Lab) to use teacher forcing during training
        Returns:
          palettes: [B, colors, 3]
        """
        B = enc_outputs.size(0)
        device = enc_outputs.device

        # initialize decoder hidden as zeros
        h = torch.zeros(1, B, DEC_HIDDEN, device=device)

        # start token: zero vector prev color
        prev_color = torch.zeros(B, self.color_dim, device=device)

        outputs = []
        for step in range(self.colors):
            prev_emb = F.relu(self.prev_proj(prev_color))  # [B, dec_hidden]
            # compute attention context using current hidden (squeeze)
            dec_hidden_squeezed = h.squeeze(0)  # [B, dec_hidden]
            context, alpha = self.attn(enc_outputs, dec_hidden_squeezed, mask=enc_mask)
            # prepare gru input
            gru_input = torch.cat([prev_emb, c_hat, context], dim=1).unsqueeze(1)  # [B,1, ...]
            out, h = self.decoder_gru(gru_input, h)  # out: [B,1,dec_hidden]
            out = out.squeeze(1)
            color_pred = self.out_fc(out)  # [B, 3] (Lab)
            outputs.append(color_pred)
            # teacher forcing?
            if teacher_forcing_colors is not None:
                prev_color = teacher_forcing_colors[:, step, :]  # teacher force
            else:
                prev_color = color_pred.detach()

        palettes = torch.stack(outputs, dim=1)  # [B, colors, 3]
        return palettes

# -----------------------------------------------------------------------------
# Full TPN (generator) wrapper
# -----------------------------------------------------------------------------
class TPN_Generator(nn.Module):
    def __init__(self, vocab_size=None, embedding_matrix=None, train_embed=False):
        super().__init__()
        self.encoder = TextEncoder(vocab_size=vocab_size, embedding_matrix=embedding_matrix, train_embed=train_embed)
        self.ca = ConditioningAugmentation(input_dim=2*ENC_HIDDEN, ca_dim=COND_DIM)
        self.decoder = PaletteDecoder(enc_dim=2*ENC_HIDDEN, cond_dim=COND_DIM, dec_hidden=DEC_HIDDEN)

    def forward(self, token_ids, lengths, enc_mask=None, teacher_forcing_colors=None):
        """
        token_ids: [B, T]
        lengths: [B] sequence lengths
        enc_mask: [B, T] boolean mask (optional; created from lengths if None)
        teacher_forcing_colors: optional ground truth palettes [B,5,3]
        returns:
          palettes: [B,5,3], mu, logvar
        """
        enc_outputs, enc_hidden = self.encoder(token_ids, lengths)  # enc_hidden [B, 2*ENC_HIDDEN]
        if enc_mask is None:
            device = token_ids.device
            maxlen = token_ids.size(1)
            enc_mask = torch.arange(maxlen, device=device).unsqueeze(0) < lengths.unsqueeze(1)
        c_hat, mu, logvar = self.ca(enc_hidden)  # [B,COND_DIM], [B,COND_DIM], [B,COND_DIM]
        palettes = self.decoder(enc_outputs, enc_mask, c_hat, teacher_forcing_colors)
        return palettes, mu, logvar

# -----------------------------------------------------------------------------
# D0 Discriminator for palettes (cGAN)
# Takes conditioning vector (pooled) and palette and outputs real/fake score
# -----------------------------------------------------------------------------
class TPN_Discriminator(nn.Module):
    def __init__(self, cond_input_dim=COND_DIM, palette_dim=PALETTE_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cond_input_dim + palette_dim, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1)
        )
        self.apply(weights_init_normal)

    def forward(self, cond_vec, palette):
        """
        cond_vec: [B, cond_input_dim] - e.g., pooled encoder representation or mu vector
        palette: [B, colors, 3] -> flatten to [B, palette_dim]
        """
        B = palette.size(0)
        p_flat = palette.view(B, -1)
        x = torch.cat([cond_vec, p_flat], dim=1)
        out = self.net(x)
        return out

# -----------------------------------------------------------------------------
# Example of how to compute shapes (not executed)
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # quick sanity check
    B = 2; T = 7; vocab = 1000
    token_ids = torch.randint(1, vocab, (B, T))
    lengths = torch.tensor([7,5])
    gen = TPN_Generator(vocab_size=vocab)
    palettes, mu, logvar = gen(token_ids, lengths)
    print("palettes", palettes.shape)  # [B,5,3]
    disc = TPN_Discriminator()
    pooled_cond = torch.randn(B, COND_DIM)
    score = disc(pooled_cond, palettes)
    print("disc score", score.shape)
