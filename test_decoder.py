import torch
import numpy as np
from decoder import HiDDeNDecoder

def test_decoder():
    DEVICE  = 'cuda' if torch.cuda.is_available() else 'cpu'
    WM_BITS = 64

    model = HiDDeNDecoder(wm_bits=WM_BITS).to(DEVICE)
    model.eval()

    print(f"Device : {DEVICE}")
    print(f"Params : {sum(p.numel() for p in model.parameters()):,}")

    # Input dummy: gambar random
    image = torch.rand(1, 3, 256, 256).to(DEVICE)
    wm_asli = torch.randint(0, 2, (1, WM_BITS)).float().to(DEVICE)

    with torch.no_grad():
        wm_pred = model(image)

    # Cek shape
    assert wm_pred.shape == (1, WM_BITS), \
        f"Shape salah! Harusnya (1,{WM_BITS}), dapat {wm_pred.shape}"

    # Cek nilai 0..1
    assert wm_pred.min() >= 0.0 and wm_pred.max() <= 1.0, \
        "Output harus 0..1 karena pakai Sigmoid!"

    # Hitung BER dengan watermark random (harusnya ~50% karena bobot acak)
    ber = model.bit_error_rate(image, wm_asli)

    print(f"\nInput  shape : {image.shape}")
    print(f"Output shape : {wm_pred.shape}")
    print(f"Output min   : {wm_pred.min().item():.4f}")
    print(f"Output max   : {wm_pred.max().item():.4f}")
    print(f"BER (acak)   : {ber:.4f}  (normal ~0.5 sebelum training)")
    print("\n✅ Decoder berjalan normal!")

if __name__ == '__main__':
    test_decoder()