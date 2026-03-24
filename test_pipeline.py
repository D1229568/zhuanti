import torch
import numpy as np
import matplotlib.pyplot as plt
from encoder     import HiDDeNEncoder
from decoder     import HiDDeNDecoder
from noise_layer import SemiFragileNoiseLayer

def test_pipeline(image_path=None):
    DEVICE  = 'cuda' if torch.cuda.is_available() else 'cpu'
    WM_BITS = 64

    encoder     = HiDDeNEncoder(wm_bits=WM_BITS).to(DEVICE)
    decoder     = HiDDeNDecoder(wm_bits=WM_BITS).to(DEVICE)
    noise_layer = SemiFragileNoiseLayer()
    encoder.eval()
    decoder.eval()

    # Siapkan input
    if image_path:
        from torchvision import transforms
        from PIL import Image
        tf  = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])
        img = tf(Image.open(image_path).convert('RGB')).unsqueeze(0).to(DEVICE)
    else:
        img = torch.rand(1, 3, 256, 256).to(DEVICE)
        print("(Gambar random — belum ada image_path)")

    wm = torch.randint(0, 2, (1, WM_BITS)).float().to(DEVICE)

    with torch.no_grad():
        # 1. Embed watermark
        wm_img, att_map = encoder(img, wm)

        # 2. Ekstrak dari gambar bersih
        wm_clean = decoder(wm_img)
        ber_clean = (((wm_clean > 0.5).float() != wm)
                     .float().mean().item())

        # 3. Cek tiap jenis attack
        attacks = {
            'identity'   : noise_layer._attack_identity,
            'jpeg_light' : noise_layer._attack_jpeg_light,
            'resize'     : noise_layer._attack_resize,
            'brightness' : noise_layer._attack_brightness,
            'jpeg_heavy' : noise_layer._attack_jpeg_heavy,
            'crop'       : noise_layer._attack_crop,
            'blur'       : noise_layer._attack_blur,
        }

        print(f"\n{'Attack':<15} {'BER':>8}  {'Verdict':>12}")
        print("-" * 40)
        ber_results = {}
        for name, fn in attacks.items():
            noisy      = fn(wm_img)
            wm_noisy   = decoder(noisy)
            ber        = ((wm_noisy > 0.5).float() != wm).float().mean().item()
            verdict    = "tahan ✅" if ber < 0.1 else "rusak ⚠️"
            print(f"  {name:<13} {ber:>8.4f}  {verdict:>12}")
            ber_results[name] = ber

        # PSNR
        mse  = ((img - wm_img)**2).mean().item()
        psnr = 10 * np.log10(1.0 / (mse + 1e-10))

    print(f"\nPSNR          : {psnr:.2f} dB")
    print(f"BER (bersih)  : {ber_clean:.4f}")
    print("\n⚠️  BER ~0.5 normal sebelum training — model belum belajar")
    print("✅  Pipeline berjalan tanpa error!\n")

    # Visualisasi
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(img.squeeze().permute(1,2,0).cpu().clamp(0,1))
    axes[0].set_title('Original')
    axes[1].imshow(wm_img.squeeze().permute(1,2,0).cpu().clamp(0,1))
    axes[1].set_title(f'Watermarked\nPSNR: {psnr:.1f} dB')
    axes[2].imshow(att_map.squeeze().cpu(), cmap='hot')
    axes[2].set_title('Attention Map\n(area sisipan WM)')
    for ax in axes:
        ax.axis('off')
    plt.tight_layout()
    plt.savefig('test_pipeline_result.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Hasil disimpan: test_pipeline_result.png")

if __name__ == '__main__':
    test_pipeline(image_path=None)
    # test_pipeline(image_path='foto.jpg')