import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image


class WatermarkDataset(Dataset):
    def __init__(self, folder, wm_bits=64, image_size=256):
        self.paths = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
        ]
        assert len(self.paths) > 0, f"Tidak ada gambar di: {folder}"

        self.wm_bits  = wm_bits
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.05, contrast=0.05),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        img = self.transform(img)
        wm  = torch.randint(0, 2, (self.wm_bits,)).float()
        return img, wm