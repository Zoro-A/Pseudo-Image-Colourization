"""
pcn.py
Palette-Conditioned Colorization Network (PCN) + Discriminator D1.

Implements:
 - U-Net style generator that takes L (grayscale) + palette conditioning and predicts ab channels
 - Conditioning network transforms 5-color palette -> spatial feature maps injected into certain skip/conv layers
 - D1: PatchGAN / simple ConvNet discriminator that conditions on palette

Design notes:
 - The U-Net encoder/decoder channel counts and exact injection layers follow a standard colorization U-Net.
 - The paper mentions injecting palette info at conv4/8/9-ish; here we inject at three levels (configurable).
 - Output is ab channels (2 channels) in Lab color space; the L channel is input unchanged except for normalization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# U-Net channel configuration (engineering choice; documented)
UNET_BASE = 64

def conv_block(in_ch, out_ch, kernel=3, stride=1, padding=1, batchnorm=True):
    layers = [nn.Conv2d(in_ch, out_ch, kernel, stride, padding)]
    if batchnorm:
        layers.append(nn.BatchNorm2d(out_ch))
    layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)

class UNetGenerator(nn.Module):
    def __init__(self, in_channels=1, out_channels=2, base_channels=UNET_BASE, palette_dim=15):
        """
        in_channels: L channel (1)
        out_channels: ab (2)
        palette_dim: flattened palette size (5*3 = 15)
        """
        super().__init__()
        self.enc1 = conv_block(in_channels, base_channels)           # 1 -> 64
        self.enc2 = conv_block(base_channels, base_channels*2)       # 64 -> 128
        self.enc3 = conv_block(base_channels*2, base_channels*4)     # 128 -> 256
        self.enc4 = conv_block(base_channels*4, base_channels*8)     # 256 -> 512
        self.enc5 = conv_block(base_channels*8, base_channels*8)     # bottleneck 512 -> 512

        self.pool = nn.MaxPool2d(2)

        # decoder
        self.up5 = nn.ConvTranspose2d(base_channels*8, base_channels*8, kernel_size=2, stride=2)
        self.dec5 = conv_block(base_channels*16, base_channels*8)
        self.up4 = nn.ConvTranspose2d(base_channels*8, base_channels*4, kernel_size=2, stride=2)
        self.dec4 = conv_block(base_channels*8, base_channels*4)
        self.up3 = nn.ConvTranspose2d(base_channels*4, base_channels*2, kernel_size=2, stride=2)
        self.dec3 = conv_block(base_channels*4, base_channels*2)
        self.up2 = nn.ConvTranspose2d(base_channels*2, base_channels, kernel_size=2, stride=2)
        self.dec2 = conv_block(base_channels*2, base_channels)

        self.final_conv = nn.Conv2d(base_channels, out_channels, kernel_size=1)

        # Conditioning network: palette -> feature maps
        # Paper uses 1x1 convs to expand palette into spatial features; we implement a small MLP then reshape.
        self.palette_fc = nn.Sequential(
            nn.Linear(palette_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True)
        )
        # We'll project palette vector into tensors matching feature map channels at chosen levels
        self.pj_conv9 = nn.Linear(512, base_channels*8)  # to inject into deepest dec features
        self.pj_conv8 = nn.Linear(512, base_channels*4)
        self.pj_conv4 = nn.Linear(512, base_channels*2)

        self.apply(self._weights_init)

    def _weights_init(self, m):
        classname = m.__class__.__name__
        if classname.find('Conv') != -1 or classname.find('Linear') != -1:
            nn.init.normal_(m.weight.data, 0.0, 0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)
        elif classname.find('BatchNorm') != -1:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
            nn.init.constant_(m.bias.data, 0.0)

    def forward(self, L, palette):
        """
        L: [B,1,H,W] single-channel luminance input (normalized)
        palette: [B, 5, 3] (Lab) -> flatten to [B,15]
        returns:
          ab_pred: [B,2,H,W]
        """
        B, _, H, W = L.shape
        p_flat = palette.view(B, -1)
        p_feat = self.palette_fc(p_flat)  # [B, 512]

        # Encoder
        e1 = self.enc1(L)     # [B,64,H,W]
        p1 = self.pool(e1)
        e2 = self.enc2(p1)    # [B,128,H/2,W/2]
        p2 = self.pool(e2)
        e3 = self.enc3(p2)    # [B,256,H/4,W/4]
        p3 = self.pool(e3)
        e4 = self.enc4(p3)    # [B,512,H/8,W/8]
        p4 = self.pool(e4)
        e5 = self.enc5(p4)    # [B,512,H/16,W/16] bottleneck

        # Inject palette into decoder features:
        # create spatial feature maps by linear proj then unsqueeze/expand
        pj9 = self.pj_conv9(p_feat).view(B, -1, 1, 1)  # [B, C, 1, 1]
        pj9 = pj9.expand(-1, -1, e5.shape[2], e5.shape[3])
        x = e5 + pj9  # add conditioning to bottleneck

        # Decoder stage 5
        x = self.up5(x)
        # concat with e4
        # inject pj_conv8 into concatenated feature after broadcasting
        pj8 = self.pj_conv8(p_feat).view(B, -1, 1, 1).expand(-1, -1, x.shape[2], x.shape[3])
        x = torch.cat([x, e4 + pj8], dim=1)
        x = self.dec5(x)

        x = self.up4(x)
        # inject pj_conv4 to lower-level features
        pj4 = self.pj_conv4(p_feat).view(B, -1, 1, 1).expand(-1, -1, x.shape[2], x.shape[3])
        x = torch.cat([x, e3 + pj4], dim=1)
        x = self.dec4(x)

        x = self.up3(x)
        x = torch.cat([x, e2], dim=1)
        x = self.dec3(x)

        x = self.up2(x)
        x = torch.cat([x, e1], dim=1)
        x = self.dec2(x)

        ab = self.final_conv(x)
        # The paper outputs ab values; be sure to scale appropriately in training/inference.
        return ab

# -----------------------------------------------------------------------------
# Discriminator D1: PatchGAN-style conv discriminator that conditions on palette
# We'll concatenate the palette as extra constant feature maps (spatially replicated)
# -----------------------------------------------------------------------------
class PCN_Discriminator(nn.Module):
    def __init__(self, in_channels=3, palette_dim=15):
        """
        in_channels: full-color image channels (L+a+b) or predicted ab concatenated with L
        We'll expect input to D to be [B, 3, H, W] (L + ab) and palette to be [B,15]
        """
        super().__init__()
        ngf = 64
        # if conditioning by appended channels, we will append replicated palette maps
        # but simpler: we'll construct conditional feature by concatenating palette replication at the start
        self.initial = nn.Sequential(
            nn.Conv2d(in_channels + palette_dim, ngf, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.model = nn.Sequential(
            nn.Conv2d(ngf, ngf*2, 4, 2, 1),
            nn.BatchNorm2d(ngf*2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ngf*2, ngf*4, 4, 2, 1),
            nn.BatchNorm2d(ngf*4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ngf*4, ngf*8, 4, 1, 1),
            nn.BatchNorm2d(ngf*8),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ngf*8, 1, 4, 1, 1)  # patch output
        )
        self.apply(self._weights_init)

    def _weights_init(self, m):
        classname = m.__class__.__name__
        if classname.find('Conv') != -1 or classname.find('Linear') != -1:
            nn.init.normal_(m.weight.data, 0.0, 0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)
        elif classname.find('BatchNorm') != -1:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
            nn.init.constant_(m.bias.data, 0.0)

    def forward(self, lab_img, palette):
        """
        lab_img: [B,3,H,W] (L + a + b)
        palette: [B,5,3] -> flatten to [B,15] and replicate spatially
        returns: patch output [B,1,H',W'] (logits)
        """
        B, _, H, W = lab_img.shape
        p_flat = palette.view(B, -1)
        # expand palette into spatial maps
        p_maps = p_flat.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)  # [B,15,H,W]
        x = torch.cat([lab_img, p_maps], dim=1)  # [B, 3+15, H, W]
        x = self.initial(x)
        x = self.model(x)
        return x

# -----------------------------------------------------------------------------
# Quick sanity check (not executed by imports)
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    B = 2; H = 256; W = 256
    L = torch.randn(B,1,H,W)
    palette = torch.randn(B,5,3)
    gen = UNetGenerator()
    ab = gen(L, palette)
    print("ab shape", ab.shape)  # [B,2,H,W]
    # D example
    lab = torch.cat([L, ab], dim=1)
    d = PCN_Discriminator()
    out = d(lab, palette)
    print("D out", out.shape)
