"""
03_make_patches.py
------------------
Step 3: cut a 64x64x64 cube around every nodule.

For each patient folder in data/processed:
    1. load the 1 mm files (<pid>_hu_1mm.npy, <pid>_mask_1mm.npy) made by script 02,
       so there's no resampling or spacing needed here
    2. find one centre per nodule with get_nodule_centres
    3. crop the CT and the mask around each centre and save them to
       data/patches/<pid>_n0_hu.npy, <pid>_n0_mask.npy, <pid>_n1_hu.npy, ...

Run from the project root:  python scripts/03_make_patches.py
Start with TEST_RUN = True, check the output, then set it to False for all 40.

Not done yet: negative (no-nodule) patches. That's the next step.
"""

import sys
from pathlib import Path
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))   # lets Python find the src folder

from src.config import PROC_DIR, PATCH_DIR, PATCH_SIZE, MERGE_DIST
from src.data_loading import load_processed, list_patients
from src.preprocessing import get_nodule_centres, crop_patch, get_negative_centres
import csv


TEST_RUN = False  # True = only the first 2 patients. Set to False for all 40.

PATCH_DIR.mkdir(parents=True, exist_ok=True)

rows = []
    
def make_patches(pid, hu, mask):
    """Save one CT patch + one mask patch per nodule. Returns how many nodules."""
    centres = get_nodule_centres(mask, merge_dist=MERGE_DIST)
    if not centres:
        raise ValueError("no nodules found")
    for i, c in enumerate(centres):
        np.save(PATCH_DIR / f"{pid}_n{i}_hu.npy",   crop_patch(hu, c, size=PATCH_SIZE))
        np.save(PATCH_DIR / f"{pid}_n{i}_mask.npy", crop_patch(mask, c, size=PATCH_SIZE))
        rows.append({"pid": pid, "hu_file": f"{pid}_n{i}_hu.npy" , "mask_file": f"{pid}_n{i}_mask.npy", \
                     "label": 1, "z" : c[0], "y": c[1], "x": c[2]})
    return len(centres)

def make_negative_patches(pid, hu, mask, n):
    """ Saves one CT patch + one mask for each no nodule patch created """
    neg_centres = get_negative_centres(hu, mask, PATCH_SIZE, n)
    if not neg_centres:
        raise ValueError("no empty patches found")
    for i, c in enumerate(neg_centres):
        mask_patch = crop_patch(mask, c , size = PATCH_SIZE)
        assert mask_patch.sum() == 0, f"{pid} neg{i} overlaps a nodule"
        np.save(PATCH_DIR / f"{pid}_neg{i}_mask.npy", mask_patch)
        np.save(PATCH_DIR / f"{pid}_neg{i}_hu.npy", crop_patch(hu, c, size = PATCH_SIZE))
        rows.append({"pid": pid, "hu_file": f"{pid}_neg{i}_hu.npy" , "mask_file": f"{pid}_neg{i}_mask.npy", \
                     "label": 0, "z" : c[0], "y": c[1], "x": c[2]})
    return len(neg_centres)
        
        
# Uses every patient folder in processed 
# To use only your sampled list instead:  patients = patient_ids
patients = list_patients(PROC_DIR)
if TEST_RUN:
    patients = patients[:2]

failed = []
for pid in patients:
    try:
        hu, mask = load_processed(pid, suffix="_1mm")
        n = make_patches(pid, hu, mask)
        neg_n = make_negative_patches(pid, hu, mask, n*2)
        
        print(pid, n, "patches &", neg_n, " negative patches")
    except Exception as e:
        print(pid, "Failed:", e)
        failed.append((pid, str(e)))

headers = rows[0].keys()
with open(PATCH_DIR / "patches.csv", mode="w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=headers)
    writer.writeheader()
    writer.writerows(rows)


print("total failed:", failed)





        
        
        
        
        
        
        
        
        
        
        
        
        