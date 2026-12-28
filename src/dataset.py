# -*- coding: utf-8 -*-
"""
dataset.py

Loads a given dataset csv files (train,val or test) and crops patch to 64x64 with offcentre 

"""
from pathlib import Path
import sys
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import torch
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))   # lets Python find the src folder

from src.config import PATCH_DIR, PATCH_SIZE, FIN_PATCH_SIZE, HU_MIN, HU_MAX#, BATCH_SIZE
#HU_MIN, HU_MAX = -1000, 400


class PatchDataset(Dataset):
    
    def __init__(self, csv_path: str | Path, train: bool = True):
        self.csv_path = Path(csv_path) 
        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV file not found at: {self.csv_path}")
        self.df = pd.read_csv(self.csv_path)
        self.train = train
    
    
    def __len__(self):
        return len(self.df) 
    
    def __getitem__(self,idx):
        row = self.df.iloc[idx]
        hu = np.load(PATCH_DIR / row["hu_file"]) 
        # mask_file = np.load(SPLIT_DIR / row["mask_file"]) # To be used in later work in segmentation task
        label = row["label"]
        # Now we need to crop patches with an offset of max 32 to off-centre nodules
        start = (PATCH_SIZE - FIN_PATCH_SIZE) // 2
        oz = oy = ox = start
        if self.train:
            oz, oy, ox = start + np.random.randint(-6, 7, size=3)   # small random shift
        patch = hu[oz:oz+FIN_PATCH_SIZE, oy:oy+FIN_PATCH_SIZE, ox:ox+FIN_PATCH_SIZE]
        if self.train:                                              # random flips
            for ax in range(3):
                if np.random.rand() < 0.5:
                    patch = np.flip(patch, axis=ax)
        patch = patch.copy() # Could just have done before in make patches
        clip_patch = np.clip(patch,HU_MIN, HU_MAX)
        scaled_patch = (clip_patch - HU_MIN) / (HU_MAX - HU_MIN) # Alternative could be Z-Score normalisation
        # Tansform to tensor, convert to float32 and add a channel dimension
        x = torch.from_numpy(scaled_patch).float().unsqueeze(0)
        y = torch.tensor(label, dtype=torch.float32)
        return x , y 
    
if __name__ == "__main__":
    """train_ds = PatchDataset(PATCH_DIR / "train.csv", train = True) # In later work will be SPLIT_DIR
    val_ds = PatchDataset(PATCH_DIR / "val.csv", train = False)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True) #batch_size=BATCH_SIZE
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=True) #batch_size=BATCH_SIZE
    xb, yb = next(iter(loader))
    print(xb.shape, yb)"""
    