# model.py — Text-Guided U-Net with segmentation
# AND text generation heads

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Conv→BN→ReLU→Conv→BN→ReLU block."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3,
                      padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=False),
            nn.Conv2d(out_ch, out_ch, 3,
                      padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=False),
        )

    def forward(self, x):
        return self.block(x)


class CrossAttentionFusion(nn.Module):
    """
    Injects text embedding into image features
    via cross-attention at the bottleneck.
    Text  → Query
    Image → Key & Value
    """
    def __init__(self, img_ch,
                 text_dim=768,
                 out_ch=512,
                 num_heads=8):
        super().__init__()
        self.proj_img  = nn.Conv2d(img_ch, out_ch, 1)
        self.proj_text = nn.Linear(text_dim, out_ch)
        self.attn      = nn.MultiheadAttention(
                             out_ch, num_heads,
                             batch_first=True,
                             dropout=0.1)
        self.proj_out  = nn.Conv2d(out_ch, out_ch, 1)
        self.norm      = nn.GroupNorm(8, out_ch)

    def forward(self, img_feat, text_emb):
        B, C, H, W = img_feat.shape
        img_proj    = self.proj_img(img_feat)
        img_seq     = img_proj.flatten(2)\
                               .permute(0, 2, 1)
        txt_q       = self.proj_text(text_emb)\
                          .unsqueeze(1)
        attended, _ = self.attn(
                          txt_q, img_seq, img_seq)
        att_map = attended.permute(0, 2, 1)\
                           .unsqueeze(-1)\
                           .expand_as(img_proj)
        out = self.norm(img_proj + att_map)
        return self.proj_out(out)


class TextGenerationHead(nn.Module):
    """
    Projects fused bottleneck features into
    text embedding space (768-dim).
    Trained to match ground-truth text embedding
    via cosine similarity loss — creating the
    seg ↔ text ↔ GT cross-modal correlation.
    """
    def __init__(self, feat_dim=512,
                 text_dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(feat_dim, 1024),
            nn.ReLU(inplace=False),
            nn.Dropout(0.2),
            nn.Linear(1024, text_dim),
            nn.LayerNorm(text_dim),
        )

    def forward(self, fused_feat):
        return self.net(fused_feat)


class TextGuidedUNet(nn.Module):
    """
    Full multimodal segmentation model.

    INPUT
    -----
    img       : (B, 1, 128, 128)  FLAIR MRI slice
    text_emb  : (B, 768)          mean-pooled text
                                   embedding

    OUTPUT
    ------
    seg_out   : (B, 1, 128, 128)  segmentation logits
    gen_text  : (B, 768)          generated text
                                   embedding
                                   (matches GT text)

    Architecture
    ------------
    Encoder  : 3 ConvBlocks  64→128→256 ch
    Bottleneck: ConvBlock    512 ch
    Fusion   : CrossAttentionFusion (8 heads)
    Decoder  : 3 ConvBlocks  256→128→64 ch
               + skip connections
    Seg head : 1×1 Conv → logits
    Text head: GAP → Linear → LayerNorm → (768,)

    Trainable params: ~11M
    """
    def __init__(self, in_ch=1, text_dim=768):
        super().__init__()
        # ── Encoder ──────────────────────────────
        self.enc1       = ConvBlock(in_ch, 64)
        self.enc2       = ConvBlock(64, 128)
        self.enc3       = ConvBlock(128, 256)
        self.pool       = nn.MaxPool2d(2)
        # ── Bottleneck + fusion ───────────────────
        self.bottleneck = ConvBlock(256, 512)
        self.fusion     = CrossAttentionFusion(
                              512, text_dim, 512, 8)
        # ── Decoder ──────────────────────────────
        self.up3  = nn.ConvTranspose2d(
                        512, 256, 2, stride=2)
        self.dec3 = ConvBlock(512, 256)
        self.up2  = nn.ConvTranspose2d(
                        256, 128, 2, stride=2)
        self.dec2 = ConvBlock(256, 128)
        self.up1  = nn.ConvTranspose2d(
                        128, 64, 2, stride=2)
        self.dec1 = ConvBlock(128, 64)
        # ── Output heads ─────────────────────────
        self.seg_head  = nn.Conv2d(64, 1, 1)
        self.text_head = TextGenerationHead(
                             feat_dim=512,
                             text_dim=text_dim)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight,
                    mode="fan_out",
                    nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, img, text_emb):
        # Encoder
        s1    = self.enc1(img)
        s2    = self.enc2(self.pool(s1))
        s3    = self.enc3(self.pool(s2))
        bn    = self.bottleneck(self.pool(s3))
        # Cross-attention fusion
        fused = self.fusion(bn, text_emb)
        # Decoder with skip connections
        d3 = self.dec3(torch.cat(
                 [self.up3(fused), s3], dim=1))
        d2 = self.dec2(torch.cat(
                 [self.up2(d3), s2], dim=1))
        d1 = self.dec1(torch.cat(
                 [self.up1(d2), s1], dim=1))
        # Outputs
        seg_out  = self.seg_head(d1)
        gen_text = self.text_head(fused)
        return seg_out, gen_text