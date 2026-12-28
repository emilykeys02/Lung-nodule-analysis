# Lung nodule classification in CT scans

A 3D convolutional neural network (PyTorch) that decides whether a small cube of a lung CT scan contains a nodule. The project covers the whole pipeline: raw DICOM scans, preprocessing, patch extraction, a patient-level train/validation/test split, training, and checks on what the model has learned.

**Best model so far: validation AUC 0.983, average precision 0.973** (54 nodule and 108 non-nodule patches from 20 patients not used in training). The test set has not been used yet.

> A learning and portfolio project. It is not a medical device and must not be used for diagnosis.

![Validation AUC and average precision per epoch for three crop sizes](results/val_auc_by_crop.png)

## Data

Scans come from the public [LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/) collection, with nodule segmentations in DICOM SEG format, downloaded from the NCI Imaging Data Commons using [`idc-index`](https://github.com/ImagingDataCommons/idc-index). No scans are included in this repository.

I downloaded 141 patients and used 139. Two were skipped (LIDC-IDRI-0325 and LIDC-IDRI-0963), an issue occured when downloading that kept failing to download the CT scans.

| Split | Patients | Nodule patches | Non-nodule patches |
|---|---|---|---|
| Train | 100 | 267 | 534 |
| Validation | 20 | 54 | 108 |
| Test | 19 | 54 | 108 |

The split is by patient, so no patient appears in more than one set.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1 | `Scripts/01_dicom_to_npy.py` | Reads CT and segmentation DICOMs, converts to Hounsfield units (HU), clips to -1000 to 400 HU and combines all of a patient's masks |
| 2 | `Scripts/02_resample_1mm.py` | Resamples every scan to 1 × 1 × 1 mm voxels, so a nodule's size means the same thing in every patient |
| 3 | `Scripts/03_make_patches.py` | Cuts a 96³ patch centred on each nodule, plus two random nodule-free patches per nodule |
| 4 | `Scripts/04_split_data.py` | Splits patches roughly 70/15/15, grouped by patient and balanced by label |
| 5 | `Scripts/05_train.py` | Trains the network, logs to TensorBoard and saves the weights with the best validation AUC |

Patches are saved larger than the network's input so each one can be cropped differently every epoch with an offset. In training, the crop is shifted by up to 6 mm on each axis and randomly flipped. In validation it is always centred.

```
├── Scripts/              pipeline steps 01 to 05, run in order
├── src/
│   ├── config.py         paths and settings
│   ├── data_loading.py   DICOM and .npy loading
│   ├── preprocessing.py  resampling, finding nodule centres, patch cropping
│   ├── dataset.py        PyTorch Dataset: crop, augment, scale to 0-1
│   ├── Simple3DCNN.py    the network
│   └── visualise.py      plots a patch in three planes with its mask
└── results/              figures used in this README
```

## Model

`Simple3DCNN` has three blocks (3×3×3 convolution, batch normalisation, ReLU, max pooling) with 16, 32 and 64 channels, then global max pooling, dropout (0.3) and one linear output. It has about 70,000 parameters.

Training used AdamW (learning rate 3e-4, halved when validation AUC stops improving for more than 15 epochs), batch size 16, 100 epochs, and binary cross-entropy with nodules weighted 2:1 to balance the classes.

## Results

All numbers are on the validation set. AUC is the chance that a random nodule patch scores higher than a random non-nodule patch (guessing = 0.5). Average precision (AP) summarises the precision-recall curve (guessing = 0.33 here, because a third of the patches are nodules).

### How much context should the model see?

I trained the same network three times, changing only the crop size:

| Crop | Best AUC | AP at that epoch | Best epoch | First epoch with AUC ≥ 0.90 |
|---|---|---|---|---|
| **32³** | **0.983** | **0.973** | 95 | 29 |
| 48³ | 0.959 | 0.950 | 98 | 70 |
| 64³ | 0.929 | 0.917 | 98 | 86 |

The smaller the crop, the faster the model learned. The 32³ model passed 0.90 about three times sooner than the 64³ model. Half of the training nodules are about 6 mm across or smaller, so in a 64 mm cube they are a tiny part of the picture, surrounded by blood vessels that look similar. 32³ crop suits the majory of the smaller nodules, but for the larger nodules this leaves little margin. For future work, using a multi-scaled model that combines 32 and 64 views of the same location following Dou et al. (2017, multi-level contextual 3D CNNs) may caputre a wider range of nodules. Alternatively a size adaptive crop at inference using a segmentation model to estimate nodule extent might be used.

![Training and validation loss for the three crop sizes](results/loss_by_crop.png)

Training and validation loss fall together, so there is no sign of overfitting. Validation loss is often the lower of the two, probably because dropout, random shifts and flips make the training patches harder.

### What went wrong first

My first 64³ models got stuck at a validation AUC of about 0.70. They used either random shifts of up to 16 mm or no augmentation at all. Without augmentation, training loss fell to about 0.05 while validation AUC stayed near 0.70, so the model was memorising the training patches.

Limiting the shift to 6 mm, adding random flips and trying smaller crops fixed this. Several settings changed along the way, so I can't say exactly how much each one contributed. An earlier, larger network (four blocks, 32³ crop) reached 0.994, but I kept the smaller one for a like-for-like comparison.

### Is it just detecting bright spots?

The non-nodule patches are centred on dark lung, so "is the middle bright?" is a possible shortcut. I tested the 32³ model on 123 crops centred on bright spots, mostly blood vessels, taken from nodule-free validation patches.

| Task (48 validation nodules) | Model AUC | Centre brightness alone |
|---|---|---|
| Nodules vs random lung | 0.98 | 0.97 |
| Nodules vs bright spots | 0.96 | 0.47 |

The model still separates nodules when brightness is no help, so it has learned more than the shortcut. But at a 0.5 threshold it wrongly flagged 34% of the bright spots, which is the main thing to improve.

![Real nodules compared with the bright spots the model wrongly flagged](results/vessel_check.png)

### How far off-centre can a nodule be?

| Shift on every axis | AUC | Nodules found (0.5 threshold) |
|---|---|---|
| 0 mm | 0.98 | 98% |
| 3 mm | 0.99 | 97% |
| 6 mm | 0.98 | 97% |
| 9 mm | 0.90 | 82% |
| 12 mm | 0.73 | 45% |

The 32³ model is reliable up to the 6 mm shift used in training, then gets worse. A sliding window over a whole scan would therefore need a stride of about 8 to 12 mm.

The bright-spot and off-centre checks used 94 of the 162 validation patches and were one-off analyses that aren't in the scripts yet.

## Limitations

- **Validation only.** The best epoch was chosen on the validation set, so 0.983 is likely to be optimistic. The test set is being kept for the final model.
- **Small validation set.** With 54 nodules from 20 patients, small differences in AUC aren't meaningful. Other 48³ runs of this network gave best AUCs between 0.949 and 0.966.
- **Easy negatives.** Non-nodule patches are random, and about 1 in 10 are centred mostly outside lung tissue.
- **Patches, not whole scans.** The model hasn't been run across a full CT, where false alarms would add up.
- **Nodule or not, only.** It doesn't predict whether a nodule is cancerous.

## Next steps

- [ ] Add blood-vessel-centred negatives and keep all negatives inside the lung
- [ ] Train the 48³ and 64³ models for longer and compare by nodule size
- [ ] Evaluate the final model once on the test set
- [ ] Run a sliding window over whole scans
- [ ] Nodule segmentation (the mask patches are already saved)

## Running it

Needs Python 3.10 or newer.

```
pip install numpy scipy pandas scikit-learn matplotlib pydicom torch torchvision tensorboard idc-index
```

1. In `src/config.py`, set `PROJECT_DIR` to your own folder and `FIN_PATCH_SIZE` to the crop size you want (32 gave the best result).
2. Download CT and SEG series from LIDC-IDRI. This gets one patient; add more IDs for more:

```python
from idc_index import IDCClient

client = IDCClient()
df = client.index
patients = ["LIDC-IDRI-0001"]
series = df[(df["collection_id"] == "lidc_idri")
            & df["Modality"].isin(["CT", "SEG"])
            & df["PatientID"].isin(patients)]["SeriesInstanceUID"].tolist()

client.download_from_selection(
    seriesInstanceUID=series,
    downloadDir="data/raw",
    dirTemplate="%collection_id/%PatientID/%Modality_%SeriesInstanceUID",
)
```

3. Run the scripts in `Scripts/` in order, from 01 to 05.
4. View training curves with `tensorboard --logdir runs`.

## Data credits

- Armato SG III, et al. *Data From LIDC-IDRI.* The Cancer Imaging Archive, 2015. https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX (CC BY 3.0)
- Armato SG III, et al. The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): a completed reference database of lung nodules on CT scans. *Medical Physics*, 2011. https://doi.org/10.1118/1.3528204
- Fedorov A, et al. DICOM re-encoding of volumetrically annotated Lung Imaging Database Consortium (LIDC) nodules. *Medical Physics*, 2020. https://doi.org/10.1002/mp.14445

The example images in this README are cropped from LIDC-IDRI scans.
