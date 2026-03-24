import torch
import torch.nn as nn
import torch.nn.functional as F
import random


class SemiFragileNoiseLayer(nn.Module):
    """
    Mensimulasikan serangan selama training.

    Semi-fragile artinya:
    - Tahan (benign): JPEG ringan, resize kecil, brightness
    - Rusak  (attack): crop besar, splice, blur kuat, JPEG berat

    Selama training, noise layer dipilih acak tiap batch
    sehingga encoder belajar mana yang harus tahan
    dan mana yang boleh rusak.
    """

    def __init__(self):
        super().__init__()

    def forward(self, image):
        # Pilih serangan acak tiap forward pass
        attack = random.choices(
            population=['identity', 'jpeg_light', 'resize',
                        'brightness', 'jpeg_heavy', 'crop', 'blur'],
            # Bobot: serangan benign lebih sering agar model
            # tidak terlalu fragile
            weights=[0.15, 0.25, 0.20, 0.15, 0.10, 0.10, 0.05],
            k=1
        )[0]
        return getattr(self, f'_attack_{attack}')(image)

    # ── Benign (harus tahan) ──────────────────────────

    def _attack_identity(self, x):
        """Tidak ada serangan"""
        return x

    def _attack_jpeg_light(self, x, quality=75):
        """JPEG kompresi ringan Q=75 — watermark harus tahan"""
        return self._jpeg_compress(x, quality)

    def _attack_resize(self, x, scale=0.8):
        """Resize ke 80% lalu kembali ke ukuran asli"""
        B, C, H, W = x.shape
        small = F.interpolate(x, scale_factor=scale,
                              mode='bilinear', align_corners=False)
        return F.interpolate(small, size=(H, W),
                             mode='bilinear', align_corners=False)

    def _attack_brightness(self, x, delta=0.1):
        """Ubah brightness ±10% — watermark harus tahan"""
        delta = random.uniform(-delta, delta)
        return torch.clamp(x + delta, 0.0, 1.0)

    # ── Malicious (boleh rusak) ───────────────────────

    def _attack_jpeg_heavy(self, x, quality=30):
        """JPEG kompresi berat Q=30 — watermark boleh rusak"""
        return self._jpeg_compress(x, quality)

    def _attack_crop(self, x, ratio=0.5):
        """
        Crop 50% area gambar lalu resize balik.
        Mensimulasikan splice/copy-paste regional.
        Watermark di area yang di-crop harus rusak.
        """
        B, C, H, W = x.shape
        h_new = int(H * ratio)
        w_new = int(W * ratio)
        y0 = random.randint(0, H - h_new)
        x0 = random.randint(0, W - w_new)
        cropped = x[:, :, y0:y0+h_new, x0:x0+w_new]
        return F.interpolate(cropped, size=(H, W),
                             mode='bilinear', align_corners=False)

    def _attack_blur(self, x, kernel_size=11):
        """Gaussian blur kuat — mensimulasikan deepfake post-processing"""
        padding = kernel_size // 2
        # Buat Gaussian kernel
        sigma = 3.0
        coords = torch.arange(kernel_size, dtype=torch.float32) - padding
        kernel_1d = torch.exp(-coords**2 / (2 * sigma**2))
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_2d = kernel_1d.outer(kernel_1d)
        kernel_2d = kernel_2d.expand(x.shape[1], 1, -1, -1).to(x.device)
        return F.conv2d(x, kernel_2d, padding=padding,
                        groups=x.shape[1])

    # ── Helper ────────────────────────────────────────

    def _jpeg_compress(self, x, quality):
        """
        Simulasi JPEG — differentiable approximation
        menggunakan quantization noise.
        Cukup untuk training, tidak perlu encode/decode betulan.
        """
        # Skala noise berdasarkan quality: makin rendah = noise makin besar
        noise_std = (100 - quality) / 100.0 * 0.1
        noise = torch.randn_like(x) * noise_std
        return torch.clamp(x + noise, 0.0, 1.0)