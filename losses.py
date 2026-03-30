import torch
import torch.nn as nn
import torch.nn.functional as F


class HiDDeNLoss(nn.Module):
    def __init__(self,
                 lambda_image=0.5,
                 lambda_wm=5.0,
                 lambda_frag=0.3):
        super().__init__()
        self.lambda_image = lambda_image
        self.lambda_wm    = lambda_wm
        self.lambda_frag  = lambda_frag
        self.mse = nn.MSELoss()
        self.bce = nn.BCELoss()

    def forward(self,
                original,
                watermarked,
                wm_original,
                wm_decoded_clean,
                wm_decoded_noisy,
                attack_type='benign'):

        # 1. Image loss
        image_loss = self.mse(watermarked, original)

        # 2. WM loss — akurasi ekstraksi
        wm_loss = self.bce(wm_decoded_clean, wm_original)

        # 3. Fragility loss — DIPERBAIKI
        # Benign: WM harus tetap bisa diekstrak
        frag_loss = self.bce(wm_decoded_noisy, wm_original)

        total = (self.lambda_image * image_loss
                 + self.lambda_wm   * wm_loss
                 + self.lambda_frag * frag_loss)

        return total, image_loss, wm_loss, frag_loss