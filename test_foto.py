import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
import torchvision.transforms as T
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

from encoder import HiDDeNEncoder
from decoder import HiDDeNDecoder

# ── Config ────────────────────────────────────────────
DEVICE      = 'cuda' if torch.cuda.is_available() else 'cpu'
WM_BITS     = 64
CHECKPOINT  = 'checkpoints/hidden_best.pt'
IMAGE_PATH  = 'foto.jpg'  # ← ganti dengan nama foto kamu

# ── Load Model ────────────────────────────────────────
encoder = HiDDeNEncoder(wm_bits=WM_BITS, base_ch=32).to(DEVICE)
decoder = HiDDeNDecoder(wm_bits=WM_BITS, base_ch=32).to(DEVICE)

ckpt = torch.load(CHECKPOINT, map_location=DEVICE)
encoder.load_state_dict(ckpt['encoder_state'])
decoder.load_state_dict(ckpt['decoder_state'])
encoder.eval()
decoder.eval()

print(f"✅ Model loaded dari epoch {ckpt['epoch']}")
print(f"   Val loss terbaik: {ckpt['val_loss']:.4f}")

# ── Load Foto ─────────────────────────────────────────
transform = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor(),
])

img_pil    = Image.open(IMAGE_PATH).convert('RGB')
img_tensor = transform(img_pil).unsqueeze(0).to(DEVICE)

# ── Generate Watermark ────────────────────────────────
wm = torch.randint(0, 2, (1, WM_BITS)).float().to(DEVICE)
print(f"\nWatermark bits: {''.join(str(int(b)) for b in wm.squeeze().tolist())}")

# ── Embed Watermark ───────────────────────────────────
with torch.no_grad():
    wm_img, att_map = encoder(img_tensor, wm)

# ── Extract Watermark ─────────────────────────────────
with torch.no_grad():
    wm_extracted = decoder(wm_img)
    bits_extracted = (wm_extracted > 0.5).float()

# ── Hitung Metrik ─────────────────────────────────────
mse  = ((img_tensor - wm_img) ** 2).mean().item()
psnr = 10 * np.log10(1.0 / (mse + 1e-10))
ber  = (bits_extracted != wm).float().mean().item()
acc  = 1 - ber

print(f"\n📊 Hasil:")
print(f"   PSNR         : {psnr:.2f} dB  {'✅ bagus' if psnr > 35 else '⚠️ kurang'}")
print(f"   WM Accuracy  : {acc*100:.1f}%    {'✅ bagus' if acc > 0.9 else '⚠️ kurang'}")
print(f"   BER          : {ber:.4f}      {'✅ authentic' if ber < 0.1 else '⚠️ tampered'}")

# ── Simpan Gambar Watermarked ─────────────────────────
to_pil = T.ToPILImage()
wm_pil = to_pil(wm_img.squeeze().cpu().clamp(0, 1))
wm_pil.save('hasil_watermarked.png')
print(f"\n💾 Gambar watermarked disimpan: hasil_watermarked.png")

# ── Visualisasi ───────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

axes[0].imshow(img_tensor.squeeze().permute(1,2,0).cpu())
axes[0].set_title('Original')
axes[0].axis('off')

axes[1].imshow(wm_img.squeeze().permute(1,2,0).cpu().clamp(0,1))
axes[1].set_title(f'Watermarked\nPSNR: {psnr:.1f} dB')
axes[1].axis('off')

axes[2].imshow(att_map.squeeze().cpu(), cmap='hot')
axes[2].set_title('Attention Map\n(area sisipan WM)')
axes[2].axis('off')

plt.suptitle(f'WM Accuracy: {acc*100:.1f}% | BER: {ber:.4f}')
plt.tight_layout()
plt.savefig('hasil_visualisasi.png', dpi=150, bbox_inches='tight')
plt.show()
print("📊 Visualisasi disimpan: hasil_visualisasi.png")