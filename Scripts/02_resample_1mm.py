"""
02_resample_1mm.py
------------------
Step 2: resample every patient to 1 mm x 1 mm x 1 mm voxels.

For each patient folder in data/processed:
    load <pid>_hu.npy, _mask.npy, _spacing.npy, resample, and save
    <pid>_hu_1mm.npy (float32) and <pid>_mask_1mm.npy (uint8) in the same folder

Run from the project root:  python scripts/02_resample_1mm.py
Already done for all 40 folders.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))   # lets Python find the src folder

import numpy as np

from src.config import PROC_DIR, NEW_SPACING
from src.data_loading import load_processed, load_spacing, list_patients
from src.preprocessing import resample_volume

TEST_RUN = False   # True = only the first 2 patients

patients = list_patients(PROC_DIR)
if TEST_RUN:
    patients = patients#[:2]

failed = []
for name in patients:
    try:
        hu, mask = load_processed(name)          # original spacing
        spacing = load_spacing(name)
        hu_resampled, mask_resampled = resample_volume(hu, mask, spacing, new_spacing=NEW_SPACING)

        # float32 / uint8 keep the files small (float64 would be ~1 GB each)
        np.save(PROC_DIR / name / f"{name}_hu_1mm.npy", hu_resampled.astype(np.float32))
        np.save(PROC_DIR / name / f"{name}_mask_1mm.npy", mask_resampled.astype(np.uint8))
        print(f"{name} done  {hu.shape} -> {hu_resampled.shape}")
    except (FileNotFoundError, ValueError, AssertionError) as e:
        failed.append((name, str(e)))

print("total failed:", failed)
