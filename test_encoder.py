import torch
import numpy as np
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from encoder import HiDDeNEncoder


def test_encoder(image_path=None):
    DEVICE  = 'cuda' if torch.cuda.is_available() else 'cpu'
    WM_BITS = 64

    # Buat model
    model = HiDDeNEncoder(wm_bits=WM_BITS, num_blocks=4, base_ch=64).to(DEVICE)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Device : {DEVICE}")
    print(f"Params : {total_params:,}")

    # Siapkan input
    if image_path:
        tf  = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])
        img = tf(Image.open(image_path).convert('RGB')).unsqueeze(0).to(DEVICE)
    else:
        img = torch.rand(1, 3, 256, 256).to(DEVICE)
        print("(Menggunakan gambar random — belum ada image_path)")

    wm = torch.randint(0, 2, (1, WM_BITS)).float().to(DEVICE)

    # Forward pass
    with torch.no_grad():
        wm_img, att_map = model(img, wm)

    # Hitung PSNR
    mse  = ((img - wm_img) ** 2).mean().item()
    psnr = 10 * np.log10(1.0 / (mse + 1e-10))
    diff = (wm_img - img).abs() * 10   # perkuat ×10 agar terlihat

    print(f"\nInput  : {img.shape}")
    print(f"Output : {wm_img.shape}")
    print(f"Att map: {att_map.shape}")
    print(f"Max diff (per piksel): {(wm_img-img).abs().max().item():.4f}")
    print(f"PSNR   : {psnr:.2f} dB  (target setelah training: >35 dB)")

    # Visualisasi
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    titles = ['Original', 'Watermarked', 'Perbedaan (×10)', 'Attention Map']
    imgs   = [
        img.squeeze().permute(1,2,0).cpu(),
        wm_img.squeeze().permute(1,2,0).cpu().clamp(0,1),
        diff.squeeze().permute(1,2,0).cpu().clamp(0,1),
        att_map.squeeze().cpu(),
    ]
    cmaps = [None, None, None, 'hot']

    for ax, title, im, cmap in zip(axes, titles, imgs, cmaps):
        ax.imshow(im, cmap=cmap)
        ax.set_title(title)
        ax.axis('off')

    plt.suptitle(f'PSNR: {psnr:.1f} dB | Max perturbation: {(wm_img-img).abs().max().item():.4f}')
    plt.tight_layout()
    plt.savefig('encoder_test_result.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\nHasil disimpan: encoder_test_result.png")
    print("✅ Encoder berjalan normal!")


if __name__ == '__main__':
    # Ganti dengan path gambar kamu, atau biarkan None untuk pakai gambar random
    #test_encoder(image_path=None)
    test_encoder(image_path='foto.jpg')