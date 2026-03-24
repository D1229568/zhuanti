from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
import torch
import torchvision.transforms as T
from PIL import Image
import numpy as np
import io
import os
import base64
import uuid

from encoder import HiDDeNEncoder
from decoder import HiDDeNDecoder

# ── Setup ─────────────────────────────────────────────
app    = FastAPI(title="Watermark API")
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
WM_BITS = 64
CHECKPOINT = '../checkpoints/hidden_best.pt'
IMG_SIZE   = 256
os.makedirs('temp', exist_ok=True)

# ── Load Model ────────────────────────────────────────
encoder = HiDDeNEncoder(wm_bits=WM_BITS).to(DEVICE)
decoder = HiDDeNDecoder(wm_bits=WM_BITS).to(DEVICE)

if os.path.exists(CHECKPOINT):
    ckpt = torch.load(CHECKPOINT, map_location=DEVICE)
    encoder.load_state_dict(ckpt['encoder_state'])
    decoder.load_state_dict(ckpt['decoder_state'])
    print(f"✅ Model loaded dari {CHECKPOINT}")
else:
    print("⚠️  Checkpoint belum ada — pakai bobot acak (training belum selesai)")

encoder.eval()
decoder.eval()

# ── CORS (izinkan React di port 5173) ─────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Helper ────────────────────────────────────────────
transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
])

def tensor_to_base64(tensor):
    """Ubah tensor gambar menjadi base64 string untuk dikirim ke frontend"""
    img = tensor.squeeze().permute(1, 2, 0).cpu().numpy()
    img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    pil = Image.fromarray(img)
    buf = io.BytesIO()
    pil.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode()

def psnr(original, watermarked):
    mse = ((original - watermarked) ** 2).mean().item()
    return 10 * np.log10(1.0 / (mse + 1e-10))

# ── Endpoints ─────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status" : "ok",
        "device" : DEVICE,
        "model"  : "loaded" if os.path.exists(CHECKPOINT) else "random weights",
        "gpu"    : torch.cuda.get_device_name(0) if DEVICE == 'cuda' else "CPU"
    }


@app.post("/embed")
async def embed_watermark(
    file: UploadFile = File(...),
    watermark: str   = Form(default=None)
):
    """
    Terima gambar + watermark bits (opsional) →
    kembalikan gambar watermarked + info
    """
    try:
        # Baca gambar
        contents = await file.read()
        img_pil  = Image.open(io.BytesIO(contents)).convert('RGB')
        img_tensor = transform(img_pil).unsqueeze(0).to(DEVICE)

        # Buat atau parse watermark bits
        if watermark:
            # User kirim string "1010110..." → ubah ke tensor
            bits = [int(b) for b in watermark if b in '01']
            bits = bits[:WM_BITS] + [0] * (WM_BITS - len(bits))
            wm_tensor = torch.tensor(bits, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        else:
            # Generate random watermark
            wm_tensor = torch.randint(0, 2, (1, WM_BITS)).float().to(DEVICE)

        # Embed watermark
        with torch.no_grad():
            wm_img, att_map = encoder(img_tensor, wm_tensor)

        # Hitung PSNR
        psnr_val = psnr(img_tensor, wm_img)

        # Convert ke base64
        original_b64   = tensor_to_base64(img_tensor)
        watermarked_b64 = tensor_to_base64(wm_img)
        attention_b64  = tensor_to_base64(
            att_map.repeat(1, 3, 1, 1)  # grayscale → RGB untuk display
        )

        return JSONResponse({
            "success"        : True,
            "original"       : original_b64,
            "watermarked"    : watermarked_b64,
            "attention_map"  : attention_b64,
            "watermark_bits" : wm_tensor.squeeze().int().tolist(),
            "psnr"           : round(psnr_val, 2),
            "message"        : f"PSNR: {psnr_val:.1f} dB — {'bagus' if psnr_val > 35 else 'training belum selesai'}"
        })

    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)


@app.post("/extract")
async def extract_watermark(
    file: UploadFile = File(...),
    original_wm: str = Form(default=None)
):
    """
    Terima gambar → ekstrak watermark bits →
    kalau ada original_wm, hitung BER (tamper detection)
    """
    try:
        contents   = await file.read()
        img_pil    = Image.open(io.BytesIO(contents)).convert('RGB')
        img_tensor = transform(img_pil).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            wm_pred = decoder(img_tensor)
            bits    = (wm_pred > 0.5).float()

        result = {
            "success"         : True,
            "extracted_bits"  : bits.squeeze().int().tolist(),
            "raw_confidence"  : wm_pred.squeeze().tolist(),
        }

        # Kalau ada watermark asli → hitung BER
        if original_wm:
            orig_bits = [int(b) for b in original_wm if b in '01']
            orig_bits = orig_bits[:WM_BITS] + [0] * (WM_BITS - len(orig_bits))
            orig_tensor = torch.tensor(orig_bits, dtype=torch.float32).unsqueeze(0).to(DEVICE)

            ber = (bits != orig_tensor).float().mean().item()
            result["ber"]      = round(ber, 4)
            result["tampered"] = ber > 0.1
            result["verdict"]  = "⚠️ TAMPERED" if ber > 0.1 else "✅ AUTHENTIC"

        return JSONResponse(result)

    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)