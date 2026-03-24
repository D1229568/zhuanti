import torch
import torch.nn as nn


class HiDDeNLoss(nn.Module):
    def __init__(self,
                 lambda_image=1.0,
                 lambda_wm=1.0,
                 lambda_frag=0.0):   # matikan fragility dulu
        super().__init__()
        self.lambda_image = lambda_image
        self.lambda_wm    = lambda_wm
        self.mse = nn.MSELoss()
        self.bce = nn.BCELoss()

    def forward(self, original, watermarked, wm_original,
                wm_decoded_clean, wm_decoded_noisy, attack_type='benign'):

        image_loss = self.mse(watermarked, original)
        wm_loss    = self.bce(wm_decoded_clean, wm_original)
        frag_loss  = self.bce(wm_decoded_noisy, wm_original)

        total = self.lambda_image * image_loss + self.lambda_wm * wm_loss
        return total, image_loss, wm_loss, frag_loss