import torch
import torch.nn as nn
import torch.nn.functional as F


class HiDDeNEncoder(nn.Module):
    """
    HiDDeN Encoder — versi simpel yang proven bekerja.
    Referensi: Zhu et al. 2018
    """
    def __init__(self, wm_bits=64, base_ch=64):
        super().__init__()

        # Image feature extractor
        self.image_pre = nn.Sequential(
            nn.Conv2d(3, base_ch, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Watermark expander: bits → spatial feature
        self.wm_expand = nn.Sequential(
            nn.Linear(wm_bits, base_ch * 256 * 256 // 256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.wm_ch = base_ch // 4

        self.wm_pre = nn.Sequential(
            nn.Linear(wm_bits, self.wm_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Fusion + reconstruction
        self.fusion = nn.Sequential(
            nn.Conv2d(base_ch + self.wm_ch, base_ch, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch, 3, 3, padding=1),
            nn.Tanh(),
        )

    def forward(self, image, watermark):
        B, C, H, W = image.shape

        # Extract image features
        img_feat = self.image_pre(image)   # (B, base_ch, H, W)

        # Expand watermark → spatial
        wm_feat = self.wm_pre(watermark)                    # (B, wm_ch)
        wm_feat = wm_feat.unsqueeze(-1).unsqueeze(-1)       # (B, wm_ch, 1, 1)
        wm_feat = wm_feat.expand(-1, -1, H, W)             # (B, wm_ch, H, W)

        # Fuse
        fused    = torch.cat([img_feat, wm_feat], dim=1)
        residual = self.fusion(fused) * 0.1

        # Attention map dummy (untuk kompatibilitas)
        att_map = torch.ones(B, 1, H, W, device=image.device) * 0.5

        wm_image = torch.clamp(image + residual, 0, 1)
        return wm_image, att_map