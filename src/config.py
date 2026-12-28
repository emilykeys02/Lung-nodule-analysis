"""
config.py
---------
All the folder paths and settings in one place.

If you move the project or the data, this is the only file you need to change.
Every other file imports its paths from here.
"""

from pathlib import Path

# Project root, e.g. D:\lung-nodule-analysis
# (the r"" stops Python reading the backslashes as special characters)
PROJECT_DIR = Path(r"D:\lung-nodule-analysis")

# Raw DICOM download: one LIDC-IDRI-xxxx folder per patient, with CT_* and SEG_* folders inside
RAW_DIR = PROJECT_DIR / "data" / "raw" / "lidc_idri"

# Output of scripts 01 and 02: one folder per patient, e.g.
#   processed\LIDC-IDRI-0033\LIDC-IDRI-0033_hu.npy        (original spacing, HU clipped)
#   processed\LIDC-IDRI-0033\LIDC-IDRI-0033_mask.npy
#   processed\LIDC-IDRI-0033\LIDC-IDRI-0033_spacing.npy   (z, y, x) in mm
#   processed\LIDC-IDRI-0033\LIDC-IDRI-0033_hu_1mm.npy    (resampled to 1 mm)
#   processed\LIDC-IDRI-0033\LIDC-IDRI-0033_mask_1mm.npy
PROC_DIR = PROJECT_DIR / "data" / "processed"

# Output of script 03: the 94x94x94 cubes around each nodule
PATCH_DIR = PROJECT_DIR / "data" / "patches"

# HU window for lung CT: -1000 is air, 400 caps bone/metal.
# Also turns the -2048 scanner padding outside the field of view into air.
HU_MIN, HU_MAX = -1000, 400

# Resampling target: every voxel becomes 1 mm x 1 mm x 1 mm
NEW_SPACING = (1, 1, 1)

# Patch settings
PATCH_SIZE = 96     # cube side in voxels (= mm after resampling)
MERGE_DIST = 8     # blobs whose centres are closer than this (mm) count as one nodule
FIN_PATCH_SIZE = 64 #changed from 64 since many nodules were <6mm

# 3dCNN settings
BATCH_SIZE = 16
EPOCHS = 100

