import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────────────
# 1. Building blocks
# ──────────────────────────────────────────────────────

class ConvBNReLU(nn.Module):
    """Conv2d → BatchNorm → ReLU (1 layer dasar)"""
    def __init__(self, in_ch, out_ch, kernel=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, stride=stride,
                      padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ResidualBlock(nn.Module):
    """
    2× ConvBNReLU dengan skip connection.
    Membantu gradient flow saat training dalam.
    """
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            ConvBNReLU(channels, channels),
            ConvBNReLU(channels, channels),
        )
        # Kalau in_ch != out_ch, pakai 1×1 conv untuk skip
        self.skip = nn.Identity()

    def forward(self, x):
        return F.relu(self.net(x) + self.skip(x))


# ──────────────────────────────────────────────────────
# 2. Attention Bottleneck (komponen kunci semi-fragile)
# ──────────────────────────────────────────────────────

class SpatialAttention(nn.Module):
    """
    Hitung attention map: piksel mana yang 'penting'
    untuk disisipkan watermark.

    Idenya:
    - Area dengan tekstur kompleks (wajah, rambut, kain)
      → attention tinggi → watermark lebih kuat di sini
    - Area polos (background, langit)
      → attention rendah → watermark tipis di sini

    Ini yang membuat semi-fragile bekerja:
    kalau area bertekstur diedit (deepfake, splice),
    watermark di sana rusak → terdeteksi.
    """
    def __init__(self, in_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, in_ch // 4, kernel_size=1),   # compress channel
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch // 4, 1, kernel_size=1),       # → 1 channel map
            nn.Sigmoid(),                                    # nilai 0..1
        )

    def forward(self, x):
        # attention_map shape: (B, 1, H, W)
        attention_map = self.conv(x)
        return x * attention_map, attention_map


class ChannelAttention(nn.Module):
    """
    SENet-style: bobot tiap channel feature map.
    Membantu model fokus pada channel yang relevan.
    """
    def __init__(self, in_ch, reduction=8):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_ch, in_ch // reduction),
            nn.ReLU(),
            nn.Linear(in_ch // reduction, in_ch),
            nn.Sigmoid(),
        )

    def forward(self, x):
        B, C, _, _ = x.shape
        w = self.fc(self.pool(x)).view(B, C, 1, 1)
        return x * w


# ──────────────────────────────────────────────────────
# 3. Watermark Projector
# ──────────────────────────────────────────────────────

class WatermarkProjector(nn.Module):
    """
    Ubah vektor watermark (B, wm_bits)
    menjadi feature map (B, wm_ch, H, W)
    agar bisa di-concat dengan feature gambar.
    """
    def __init__(self, wm_bits, wm_ch):
        super().__init__()
        self.wm_ch = wm_ch
        self.net = nn.Sequential(
            nn.Linear(wm_bits, 256),
            nn.ReLU(),
            nn.Linear(256, wm_ch),
            nn.ReLU(),
        )

    def forward(self, wm, h, w):
        # wm: (B, wm_bits) → (B, wm_ch) → (B, wm_ch, H, W)
        feat = self.net(wm)                        # (B, wm_ch)
        feat = feat.unsqueeze(-1).unsqueeze(-1)    # (B, wm_ch, 1, 1)
        feat = feat.expand(-1, -1, h, w)           # (B, wm_ch, H, W)
        return feat


# ──────────────────────────────────────────────────────
# 4. HiDDeN Encoder + Attention (main class)
# ──────────────────────────────────────────────────────

class HiDDeNEncoder(nn.Module):
    """
    Encoder semi-fragile watermark berbasis HiDDeN
    dengan Attention Bottleneck.

    Alur:
        image (B,3,H,W) ──┐
                           ├→ [feature extraction]
        watermark (B,W) ──┘      ↓
                           [attention bottleneck]
                                  ↓
                           [reconstruction]
                                  ↓
                           residual + image → output (B,3,H,W)

    Args:
        wm_bits   : jumlah bit watermark, default 64
        num_blocks: kedalaman jaringan, default 4
        base_ch   : lebar channel, default 64

    Cara pakai:
        encoder = HiDDeNEncoder(wm_bits=64)
        wm_image = encoder(image, watermark)
    """

    def __init__(self, wm_bits=64, num_blocks=4, base_ch=64):
        super().__init__()

        wm_ch = base_ch // 2   # channel untuk watermark feature map

        # ── Stem: gambar → feature map awal ──────────────
        self.stem = ConvBNReLU(3, base_ch, kernel=3)

        # ── Encoder blocks: perdalam fitur ───────────────
        self.encoder_blocks = nn.Sequential(
            *[ResidualBlock(base_ch) for _ in range(num_blocks // 2)]
        )

        # ── Watermark projector ───────────────────────────
        self.wm_proj = WatermarkProjector(wm_bits, wm_ch)

        # ── Fusion conv setelah concat (base_ch + wm_ch → base_ch) ──
        self.fusion = ConvBNReLU(base_ch + wm_ch, base_ch)

        # ── Attention bottleneck ──────────────────────────
        self.channel_att = ChannelAttention(base_ch)
        self.spatial_att = SpatialAttention(base_ch)

        # ── Decoder blocks: rekonstruksi ke piksel ────────
        self.decoder_blocks = nn.Sequential(
            *[ResidualBlock(base_ch) for _ in range(num_blocks // 2)]
        )

        # ── Output head: feature → residual 3ch ──────────
        self.out_head = nn.Sequential(
            ConvBNReLU(base_ch, base_ch // 2),
            nn.Conv2d(base_ch // 2, 3, kernel_size=1),
            nn.Tanh(),
        )

        # Inisialisasi bobot
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight,
                                        mode='fan_out',
                                        nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, image, watermark):
        """
        Args:
            image     : Tensor (B, 3, H, W), nilai 0..1
            watermark : Tensor (B, wm_bits), nilai 0 atau 1

        Returns:
            wm_image      : Tensor (B, 3, H, W) — gambar + WM invisible
            attention_map : Tensor (B, 1, H, W) — visualisasi area sisipan
        """
        B, _, H, W = image.shape

        # ── 1. Ekstrak fitur dari gambar ──────────────────
        feat = self.stem(image)            # (B, base_ch, H, W)
        feat = self.encoder_blocks(feat)   # (B, base_ch, H, W)

        # ── 2. Proyeksikan watermark → feature map ────────
        wm_feat = self.wm_proj(watermark, H, W)   # (B, wm_ch, H, W)

        # ── 3. Gabungkan fitur gambar + watermark ─────────
        feat = torch.cat([feat, wm_feat], dim=1)  # (B, base_ch+wm_ch, H, W)
        feat = self.fusion(feat)                   # (B, base_ch, H, W)

        # ── 4. Attention bottleneck ───────────────────────
        feat = self.channel_att(feat)              # bobot per-channel
        feat, attention_map = self.spatial_att(feat)  # bobot per-piksel

        # ── 5. Rekonstruksi ───────────────────────────────
        feat = self.decoder_blocks(feat)           # (B, base_ch, H, W)

        # ── 6. Output: residual kecil ditambah ke gambar asli ──
        # Skala 0.1 → perubahan piksel maksimal ±0.1 (invisible)
        residual = self.out_head(feat) * 0.1       # (B, 3, H, W)
        wm_image = torch.clamp(image + residual, 0.0, 1.0)

        return wm_image, attention_map