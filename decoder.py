import torch
import torch.nn as nn


class HiDDeNDecoder(nn.Module):
    """
    HiDDeN Decoder — versi simpel proven bekerja.
    """
    def __init__(self, wm_bits=64, base_ch=64):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(3, base_ch, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc   = nn.Linear(base_ch, wm_bits)
        self.sig  = nn.Sigmoid()

    def forward(self, image):
        feat = self.layers(image)
        feat = self.pool(feat).squeeze(-1).squeeze(-1)
        return self.sig(self.fc(feat))

    def predict_bits(self, image):
        with torch.no_grad():
            return (self.forward(image) > 0.5).float()

    def bit_error_rate(self, image, original_wm):
        predicted = self.predict_bits(image)
        return (predicted != original_wm).float().mean().item()