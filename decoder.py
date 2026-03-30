import torch
import torch.nn as nn


class HiDDeNDecoder(nn.Module):
    """
    Mengekstrak watermark bits dari gambar.

    Menerima gambar (bisa watermarked, bisa sudah diserang),
    mengeluarkan prediksi watermark bits (0 atau 1).

    Setelah training:
    - Gambar tidak dimanipulasi → BER rendah  → AUTHENTIC
    - Gambar dimanipulasi       → BER tinggi  → TAMPERED
    """

    def __init__(self, wm_bits=64, base_ch=64):
        super().__init__()

        # ── Feature extractor ─────────────────────────
        # Makin dalam → makin paham konteks gambar
        self.features = nn.Sequential(
            # Block 1 — fitur lokal (tepi, tekstur)
            nn.Conv2d(3, base_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch, base_ch, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.ReLU(inplace=True),

            # Block 2 — fitur menengah
            nn.Conv2d(base_ch, base_ch * 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch * 2, base_ch * 2, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_ch * 2),
            nn.ReLU(inplace=True),

            # Block 3 — fitur global
            nn.Conv2d(base_ch * 2, base_ch * 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch * 4, base_ch * 4, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_ch * 4),
            nn.ReLU(inplace=True),

            # Global average pool → 1 vektor per gambar
            nn.AdaptiveAvgPool2d(1),
        )

        # ── Classifier: vektor → bits ──────────────────
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(base_ch * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, wm_bits),
            nn.Sigmoid(),   # output 0..1, ambil threshold 0.5
        )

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

    def forward(self, image):
        """
        Args:
            image: Tensor (B, 3, H, W), nilai 0..1

        Returns:
            bits: Tensor (B, wm_bits), nilai 0..1
                  → ambil (bits > 0.5).float() untuk dapat 0/1
        """
        feat = self.features(image)
        return self.classifier(feat)

    def predict_bits(self, image):
        """Helper: langsung keluarkan bits biner 0/1"""
        with torch.no_grad():
            prob = self.forward(image)
            return (prob > 0.5).float()

    def bit_error_rate(self, image, original_wm):
        """
        Hitung BER antara WM yang diekstrak vs WM asli.
        BER = proporsi bit yang salah (0.0 = sempurna, 1.0 = semua salah)

        Digunakan untuk keputusan tamper:
            BER < 0.1  → AUTHENTIC
            BER >= 0.1 → TAMPERED
        """
        predicted = self.predict_bits(image)
        ber = (predicted != original_wm).float().mean().item()
        return ber