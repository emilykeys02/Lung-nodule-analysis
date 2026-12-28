# -*- coding: utf-8 -*-
"""
05_train.py

The application of the model (so far just 3D_CNN), using and saving the best AUC
across epochs. 
"""


import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim 
import sys
from pathlib import Path
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.append(str(Path(__file__).resolve().parents[1]))   # lets Python find the src folder


from src.dataset import PatchDataset
from src.Simple3DCNN import Simple3DCNN
from src.config import BATCH_SIZE, EPOCHS, PATCH_DIR

#set seeds
np.random.seed(42)
torch.manual_seed(42)

from datetime import datetime
run_name = datetime.now().strftime("%Y%m%d-%H%M%S")
ROOT = Path(__file__).resolve().parents[1]          # D:\lung-nodule-analysis
writer = SummaryWriter(ROOT / "runs" / f"simple3dcnn_{run_name}")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_ds = PatchDataset(PATCH_DIR / "train.csv", train = True) # In later work will be SPLIT_DIR
val_ds = PatchDataset(PATCH_DIR / "val.csv", train = False)

train_data = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_data = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)


xb, yb = next(iter(train_data))
print(xb.shape, yb)

model = Simple3DCNN().to(device)
pos_weight = torch.tensor([564/282], device=device) #split of 2:1 weighted equally
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = optim.AdamW(model.parameters(), lr = 3e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=15)

#Saving best model
best_auc = 0.0
ckpt_path = ROOT/ "models" / f"simple3dcnn_{run_name}.pt"
ckpt_path.parent.mkdir(exist_ok=True)

#Running the model

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    for xb, yb in train_data:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb).squeeze(1)
        loss = criterion(logits, yb.float())
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    model.eval()
    correct, total, val_loss = 0, 0, 0.0
    all_probs, all_labels = [], []
    with torch.no_grad():
        for xb, yb in val_data:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb).squeeze(1)
            val_loss += criterion(logits, yb.float()).item()
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).long()
            correct += (preds == yb).sum().item()
            total += yb.size(0)
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(yb.cpu().numpy())
    val_auc = roc_auc_score(all_labels, all_probs)
    val_ap = average_precision_score(all_labels, all_probs)
    scheduler.step(val_auc)
    lr = optimizer.param_groups[0]["lr"]
    writer.add_scalar("loss/train", running_loss / len(train_data), epoch)
    writer.add_scalar("loss/val", val_loss / len(val_data), epoch)
    writer.add_scalar("acc/val", correct / total, epoch)
    writer.add_scalar("auc/val", val_auc, epoch)
    writer.add_scalar("ap/val", average_precision_score(all_labels, all_probs), epoch)
    writer.add_pr_curve("pr/val", np.array(all_labels), np.array(all_probs), epoch)
    writer.flush()

    

    print(f"epoch {epoch+1}: train loss {running_loss/len(train_data):.3f}, "
          f"val loss {val_loss/len(val_data):.3f}, acc {correct/total:.3f}, "
          f"auc {val_auc:.3f}, ap {val_ap:.3f}, lr {lr:.1e}")

    if val_auc > best_auc:
        best_auc = val_auc
        torch.save(model.state_dict(), ckpt_path)
        print(f"  saved new best (AUC {best_auc:.3f})")

print('Finished Training')
writer.close()
