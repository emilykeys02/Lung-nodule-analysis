"""
01_dicom_to_npy.py
------------------
Step 1: raw DICOM  ->  .npy files, one folder per patient.

For each LIDC-IDRI-xxxx folder in data/raw/lidc_idri:
    load CT + SEG with load_patient, clip HU to [-1000, 400], and save
    processed/<pid>/<pid>_hu.npy, _mask.npy and _spacing.npy

Run from the project root:  python scripts/01_dicom_to_npy.py
Already done for your 40 patients (0842 failed: frame/UID count mismatch).
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))   # lets Python find the src folder

import numpy as np

from src.config import RAW_DIR, PROC_DIR, HU_MIN, HU_MAX
from src.data_loading import load_patient

TEST_RUN = False   # True = only the first 2 patients, to check it works first

PROC_DIR.mkdir(parents=True, exist_ok=True)

patient_dirs = sorted(RAW_DIR.glob("LIDC-IDRI-*"))   # sorted so the order is the same every run
if TEST_RUN:
    patient_dirs = patient_dirs#[:2]

failed = []
for patient_dir in patient_dirs:
    name = patient_dir.name
    try:
        hu, mask, spacing = load_patient(patient_dir)
        hu_clipped = np.clip(hu, HU_MIN, HU_MAX)

        pat_out = PROC_DIR / name
        pat_out.mkdir(exist_ok=True)
        np.save(pat_out / f"{name}_hu.npy", hu_clipped)
        np.save(pat_out / f"{name}_mask.npy", mask)
        np.save(pat_out / f"{name}_spacing.npy", np.array(spacing))
        print(f"{name} done")
    except (FileNotFoundError, ValueError, AssertionError) as e:
        failed.append((name, str(e)))

print("total failed:", failed)
