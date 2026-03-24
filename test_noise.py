import torch
from noise_layer import SemiFragileNoiseLayer

def test_noise():
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    noise  = SemiFragileNoiseLayer()

    image = torch.rand(2, 3, 256, 256).to(DEVICE)

    attacks = ['identity', 'jpeg_light', 'resize',
               'brightness', 'jpeg_heavy', 'crop', 'blur']

    print(f"Input shape: {image.shape}\n")

    for attack in attacks:
        out = getattr(noise, f'_attack_{attack}')(image)

        # Shape harus tetap sama
        assert out.shape == image.shape, \
            f"{attack}: shape berubah! {image.shape} → {out.shape}"

        # Nilai harus tetap 0..1
        assert out.min() >= -0.01 and out.max() <= 1.01, \
            f"{attack}: nilai di luar 0..1! min={out.min():.3f} max={out.max():.3f}"

        diff = (out - image).abs().mean().item()
        print(f"  {attack:<15} shape: {out.shape} | "
              f"avg diff: {diff:.4f} ✅")

    print("\n✅ Semua attack berjalan normal!")

if __name__ == '__main__':
    test_noise()