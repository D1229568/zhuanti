import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # ← tambahkan ini PALING ATAS


import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import math
import os

from encoder      import HiDDeNEncoder
from decoder      import HiDDeNDecoder
from noise_layer  import SemiFragileNoiseLayer
from losses       import HiDDeNLoss
from dataset      import WatermarkDataset


# ── Config ────────────────────────────────────────────
DATA_DIR   = 'data/train'
WM_BITS    = 64
BATCH_SIZE = 8
EPOCHS     = 50
LR         = 1e-4
DEVICE     = 'cuda' if torch.cuda.is_available() else 'cpu'
SAVE_PATH  = 'checkpoints'
RESUME     = True   # ← True = lanjut dari checkpoint, False = mulai ulang
os.makedirs(SAVE_PATH, exist_ok=True)

# ── Model ─────────────────────────────────────────────
encoder     = HiDDeNEncoder(wm_bits=WM_BITS).to(DEVICE)
decoder     = HiDDeNDecoder(wm_bits=WM_BITS).to(DEVICE)
noise_layer = SemiFragileNoiseLayer()
criterion   = HiDDeNLoss(lambda_image=0.5, lambda_wm=5.0, lambda_frag=0.3)

optimizer = torch.optim.Adam(
    list(encoder.parameters()) + list(decoder.parameters()),
    lr=LR, weight_decay=1e-5
)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=EPOCHS
)

# ── Data ──────────────────────────────────────────────
dataset  = WatermarkDataset(DATA_DIR, WM_BITS)
n_val    = max(1, int(len(dataset) * 0.1))
train_ds, val_ds = random_split(dataset, [len(dataset) - n_val, n_val])
train_dl = DataLoader(train_ds, BATCH_SIZE, shuffle=True,  num_workers=0)
val_dl   = DataLoader(val_ds,   BATCH_SIZE, shuffle=False, num_workers=0)

print(f"Device     : {DEVICE}")
print(f"Train data : {len(train_ds)} gambar")
print(f"Val data   : {len(val_ds)} gambar")
print(f"Encoder    : {sum(p.numel() for p in encoder.parameters()):,} params")
print(f"Decoder    : {sum(p.numel() for p in decoder.parameters()):,} params")

# ── Resume dari checkpoint ────────────────────────────
start_epoch   = 1
best_val_loss = float('inf')
checkpoint_path = f'{SAVE_PATH}/hidden_best.pt'

if RESUME and os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    encoder.load_state_dict(checkpoint['encoder_state'])
    decoder.load_state_dict(checkpoint['decoder_state'])
    optimizer.load_state_dict(checkpoint['optimizer_state'])
    start_epoch   = checkpoint['epoch'] + 1
    best_val_loss = checkpoint['val_loss']
    print(f"\n✅ Resume dari epoch {start_epoch} (val_loss terbaik: {best_val_loss:.4f})")
else:
    print(f"\n🆕 Mulai training dari awal")

if start_epoch > EPOCHS:
    print("🎉 Training sudah selesai semua epoch!")
    exit()

# ── Training Loop ─────────────────────────────────────
for epoch in range(start_epoch, EPOCHS + 1):

    # ── Train ──────────────────────────────────────
    encoder.train()
    decoder.train()
    train_loss = train_wm_acc = 0.0

    for imgs, wms in tqdm(train_dl,
                          desc=f'Epoch {epoch:02d}/{EPOCHS}',
                          leave=False):
        imgs, wms = imgs.to(DEVICE), wms.to(DEVICE)

        wm_imgs, _  = encoder(imgs, wms)
        wm_clean    = decoder(wm_imgs)
        noisy_imgs  = noise_layer(wm_imgs)
        wm_noisy    = decoder(noisy_imgs)

        loss, l_img, l_wm, l_frag = criterion(
            imgs, wm_imgs, wms,
            wm_clean, wm_noisy,
            'benign'
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(encoder.parameters()) + list(decoder.parameters()),
            max_norm=1.0
        )
        optimizer.step()

        train_loss   += loss.item()
        preds         = (wm_clean > 0.5).float()
        train_wm_acc += (preds == wms).float().mean().item()

    # ── Validasi ───────────────────────────────────
    encoder.eval()
    decoder.eval()
    val_loss = val_wm_acc = val_psnr = 0.0

    with torch.no_grad():
        for imgs, wms in val_dl:
            imgs, wms = imgs.to(DEVICE), wms.to(DEVICE)

            wm_imgs, _  = encoder(imgs, wms)
            wm_clean    = decoder(wm_imgs)
            noisy_imgs  = noise_layer(wm_imgs)
            wm_noisy    = decoder(noisy_imgs)

            loss, l_img, l_wm, l_frag = criterion(
                imgs, wm_imgs, wms, wm_clean, wm_noisy
            )
            val_loss   += loss.item()

            preds       = (wm_clean > 0.5).float()
            val_wm_acc += (preds == wms).float().mean().item()

            mse        = ((imgs - wm_imgs) ** 2).mean().item()
            val_psnr  += 10 * math.log10(1.0 / (mse + 1e-10))

    scheduler.step()

    n_train = len(train_dl)
    n_val_  = len(val_dl)

    print(
        f"Epoch {epoch:02d} | "
        f"Loss: {train_loss/n_train:.4f} | "
        f"WM Acc: {train_wm_acc/n_train*100:.1f}% | "
        f"Val Loss: {val_loss/n_val_:.4f} | "
        f"Val WM Acc: {val_wm_acc/n_val_*100:.1f}% | "
        f"PSNR: {val_psnr/n_val_:.1f} dB"
    )

    # ── Simpan checkpoint tiap epoch ───────────────
    # Simpan checkpoint terakhir (untuk resume)
    torch.save({
        'epoch'          : epoch,
        'encoder_state'  : encoder.state_dict(),
        'decoder_state'  : decoder.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'val_loss'       : val_loss / n_val_,
        'wm_bits'        : WM_BITS,
    }, f'{SAVE_PATH}/hidden_last.pt')  # ← selalu overwrite

    # Simpan model terbaik terpisah
    if val_loss / n_val_ < best_val_loss:
        best_val_loss = val_loss / n_val_
        torch.save({
            'epoch'          : epoch,
            'encoder_state'  : encoder.state_dict(),
            'decoder_state'  : decoder.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'val_loss'       : best_val_loss,
            'wm_bits'        : WM_BITS,
        }, f'{SAVE_PATH}/hidden_best.pt')  # ← hanya kalau lebih baik
        print(f"  ✅ Best model tersimpan (val_loss: {best_val_loss:.4f})")

print("\n🎉 Training selesai!")
print(f"Model terbaik: {SAVE_PATH}/hidden_best.pt")
