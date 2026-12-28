"""
preprocessing.py
----------------
Functions that CHANGE the data, one step each.

    resample_volume     put every scan on the same 1 mm grid
    get_nodule_centres  find one (z, y, x) centre per nodule in a mask
    crop_patch          cut a 96x96x96 cube around a centre
"""

import numpy as np
from scipy import ndimage
import random

random.seed(42)

def resample_volume(hu, mask, spacing, new_spacing=(1, 1, 1)):
    """Re-grid the CT and mask so every voxel is new_spacing mm.

    The scan itself doesn't change: we just pick new sample points every 1 mm
    and interpolate between the old voxels. After this, a 10 mm nodule spans
    ~10 voxels in every patient, whatever scanner they were on.

    e.g. LIDC-IDRI-0001: spacing (2.5, 0.703, 0.703), shape (133, 512, 512)
         -> shape (332, 360, 360)
    """
    zoom_factor = np.array(spacing) / np.array(new_spacing)
    hu_resampled = ndimage.zoom(hu, zoom_factor, order=1)      # order=1: linear interpolation for CT
    mask_resampled = ndimage.zoom(mask, zoom_factor, order=0)  # order=0: nearest neighbour, mask stays 0/1
    return hu_resampled, mask_resampled


def get_nodule_centres(mask, merge_dist=8):
    """One (z, y, x) centre per nodule.

    1. ndimage.label gives each separate blob of 1s its own number.
    2. center_of_mass gives the middle of each blob.
    3. Blobs whose centres are closer than merge_dist (mm, since voxels are 1 mm)
       are merged into one nodule, with a size-weighted centre. This fixes cases
       like 0001, where one nodule's mask was split into 2 blobs.
    """
    
    labeled, n = ndimage.label(mask, structure=np.ones((3, 3, 3))) # joing voxels that touch at an edge or corner
    if n == 0:
        return []
    centres = [np.array(c) for c in ndimage.center_of_mass(mask, labeled, range(1, n + 1))]
    sizes = ndimage.sum(mask, labeled, range(1, n + 1))

    merged = []   # each item: [centre, total_size]
    for c, s in zip(centres, sizes):
        for item in merged:
            if np.linalg.norm(item[0] - c) < merge_dist:   # distance in mm (1 mm voxels)
                total = item[1] + s
                item[0] = (item[0] * item[1] + c * s) / total   # size-weighted centre
                item[1] = total
                break
        else:   # for/else: runs only if the loop didn't break, i.e. no close group found
            merged.append([c, s])
    return [tuple(m[0]) for m in merged]


def crop_patch(volume, centre, size):
    """Cut a size x size x size cube out of volume, centred on centre (z, y, x)."""
    half = size // 2
    z, y, x = [int(round(c)) for c in centre]
    # pad first so cubes near the edge still work
    # (pads with the volume's minimum: -1000 / air for the clipped CT, 0 for the mask)
    padded = np.pad(volume, half, mode="constant", constant_values=volume.min())
    # padding by half on every side shifts every index by half, so move the centre too
    z, y, x = z + half, y + half, x + half
    return padded[z-half:z+half, y-half:y+half, x-half:x+half]


def get_negative_centres(hu, mask, size, n=10):
    coords = []
    z, y, x = hu.shape
    border = size // 2
    z , y , x = z - border, y - border, x - border 
    tries = 0
    while len(coords) < n and tries<1000:
        tries +=1
        # avoid edges of datasets
        coord = (random.randint(border, z), random.randint(border, y), random.randint(border, x))
        if -900 <= hu[coord] <=-500:
            no_nodule_patch = crop_patch(mask, coord, size=96)
            if no_nodule_patch.sum() == 0:
                coords.append(coord)
    return coords
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    