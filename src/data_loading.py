"""
data_loading.py
---------------
Functions that READ data. Nothing in here changes the data.

    load_patient(patient_dir)      raw DICOM folder  -> hu, mask, spacing
    load_processed(pid, suffix)    saved .npy files  -> hu, mask (and spacing)
"""

from pathlib import Path

import numpy as np
import pydicom

from src.config import PROC_DIR


def load_patient(patient_dir):
    """Read one patient's raw DICOM CT and SEG into numpy arrays.

    patient_dir : path to a raw LIDC-IDRI-xxxx folder (takes a folder, not a patient ID)
    seg_index   : which SEG file to use if there are several (0 = first in sorted order)

    Returns hu_volume (z, y, x) float32 in HU, mask (z, y, x) uint8 0/1,
    and spacing (z, y, x) in mm.
    """
    patient_dir = Path(patient_dir)

    # 1. find the CT folder and the SEG files
    ct_dirs = [p for p in patient_dir.rglob("CT_*") if p.is_dir()]
    seg_files = sorted(patient_dir.rglob("SEG_*/*.dcm"))

    if not ct_dirs or not seg_files:
        raise FileNotFoundError(f"{patient_dir.name}: missing CT or SEG")
    ct_dir = ct_dirs[0]


    # 2. read CT slices, sort by z position
    ct_slices = [pydicom.dcmread(f) for f in ct_dir.glob("*.dcm")]
    ct_slices.sort(key=lambda ds: float(ds.ImagePositionPatient[2]))
    index_by_uid = {ds.SOPInstanceUID: i for i, ds in enumerate(ct_slices)}

    # 3. CT volume in Hounsfield units (per-slice rescale)
    hu_volume = np.stack([
        ds.pixel_array.astype(np.float32) * float(ds.RescaleSlope)
        + float(ds.RescaleIntercept)
        for ds in ct_slices
    ])
    
    
    # 4. referenced CT slice UID for each SEG frame, in frame order
    mask = np.zeros(hu_volume.shape, dtype=np.uint8)
    for seg_file in seg_files:
    
        seg_ds = pydicom.dcmread(seg_file)
        frame_uids = []
        for frame in seg_ds.PerFrameFunctionalGroupsSequence:
            for derivation in getattr(frame, "DerivationImageSequence", []):
                for source in getattr(derivation, "SourceImageSequence", []):
                    frame_uids.append(source.ReferencedSOPInstanceUID)
    
        missing = [u for u in frame_uids if u not in index_by_uid]
        if missing:
            raise ValueError(f"{patient_dir.name}: {len(missing)} SEG frames reference CT slices not found")
    
        # 5. place each frame on the slice it references
        seg_frames = seg_ds.pixel_array
        if seg_frames.ndim == 2: 
            seg_frames = seg_frames[np.newaxis]
        assert len(frame_uids) == len(seg_frames), "frame/UID count mismatch"
        
        for uid, frame in zip(frame_uids, seg_frames):
            mask[index_by_uid[uid]] |= frame.astype(np.uint8)  # |= bitwise OR keeps a voxel as 1 if any frame marks it

    # 6. voxel spacing (z, y, x) in mm
    z_positions = [float(ds.ImagePositionPatient[2]) for ds in ct_slices]
    spacing = (abs(float(np.diff(z_positions).mean())),
               float(ct_slices[0].PixelSpacing[0]),
               float(ct_slices[0].PixelSpacing[1]))

    return hu_volume, mask, spacing


def load_processed(pid, suffix=""):
    """Load one patient's saved .npy files from data/processed.

    pid    : patient ID, e.g. "LIDC-IDRI-0033"
    suffix : ""     -> original spacing:  <pid>_hu.npy,     <pid>_mask.npy
             "_1mm" -> resampled to 1 mm: <pid>_hu_1mm.npy, <pid>_mask_1mm.npy

    Builds the path from the ID, e.g.
        D:\\lung-nodule-analysis\\data\\processed\\LIDC-IDRI-0033\\LIDC-IDRI-0033_hu_1mm.npy
    """
    folder = PROC_DIR / pid                              # ...\processed\LIDC-IDRI-0033
    hu = np.load(folder / f"{pid}_hu{suffix}.npy")       # f-string swaps in the ID and suffix
    mask = np.load(folder / f"{pid}_mask{suffix}.npy")
    assert hu.shape == mask.shape, f"{pid}: CT {hu.shape} and mask {mask.shape} shapes differ"
    return hu, mask


def load_spacing(pid):
    """Load the original (z, y, x) voxel spacing saved by script 01."""
    return np.load(PROC_DIR / pid / f"{pid}_spacing.npy")


def list_patients(folder=PROC_DIR):
    """All LIDC-IDRI-xxxx folder names in a folder, sorted so the order is the same every run."""
    return [p.name for p in sorted(Path(folder).glob("LIDC-IDRI-*")) if p.is_dir()]
