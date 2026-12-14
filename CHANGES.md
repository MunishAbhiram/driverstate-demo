# Changes: making DriverState work on real photos

Branch: `real-photo-robustness`

## Read this first: what is and isn't verified

- **Trained, and now partly robust to outside photos.** The EfficientNet-B0 model was trained on State Farm (92.2% test accuracy on 5 unseen drivers), then fine-tuned on about 410 real Google Images thumbnails (plus 20 State Farm photos so it did not forget). On 40 Google photos it never saw, group-level top-1 went from 10% to about 62%; of those the gates accept, 17 of 24 are correct, and 2 of 55 non-driver images are wrongly accepted. It is still far from reliable: some real photos are rejected as unclear. See the last section.
- **What I did verify** (27 tests plus end-to-end runs on a synthetic dataset): the driver-wise split, the augmentation (it never mirrors an image), the person crop, the calibration maths, the TFLite export (matches Keras to 0.0006), and that the Flask app loads and serves a bundle the script produced. I also checked that the original MobileNetV2 models still serve exactly as before.
- **What I could not verify:** the pretrained weights and the person-detector model live on `storage.googleapis.com`, which my workspace blocks. The script downloads both on Colab. I built guard rails for the detector (see "Person cropping") because I couldn't test it against the real model file.
- **Nothing existing was deleted.** The bundle is committed in `models/effb0/` as split parts (the app joins them at start-up); without that folder the app falls back to the old MobileNetV2 ensemble.

## Why real photos were failing (from reading the repo)

1. **Narrow data.** One fixed dashboard camera, 26 drivers. A model can learn "this driver, this seat, this lighting" instead of "this posture".
2. **Framing gap.** In State Farm the driver fills the frame. Real photos have the driver small, off-centre, or in a wide cabin shot.
3. **Gates tuned by hand on a few web photos.** The git history shows rules and thresholds being adjusted so individual photos pass ("Accept clear radio use from unfamiliar scenes", "Train phone-call recognition on external image", the phone-group vote, the safe-driving rescue), and `rejection_thresholds.json` lists the five web images used in training. That helps those photos but can't be measured and probably doesn't transfer.
4. **The reference-embedding gate only knows State Farm.** Any real photo is "far" from a bank made purely of State Farm frames, which is a likely cause of real photos being rejected as "not a driver image".
5. **Housekeeping.** `training.ipynb` (referenced in the README) isn't in the repo, and `models/driverstate_cnn.tflite` is actually the MobileNetV2, not the custom CNN.

## What changed, per request

### 1. Driver-wise split
`training/calibration.py: driver_split`, used by `training/train.py`.
- Whole drivers go to train / val / test (about 60 / 20 / 20 by image count). It tries 300 seeded random driver orders and keeps the best-balanced one.
- The split is saved to `splits.json` and reused, so the CNN and EfficientNet are compared on identical drivers. An assertion fails the run if a driver appears in two splits.
- With 26 drivers the test set is only about 5 drivers, so expect noisy numbers. The script reports per-driver test accuracy so you can see the spread.

### 2. Strong augmentation, no horizontal flips
`training/augment.py`. Flipping would turn "right hand" into "left hand" (c1/c3, c2/c4), so there is no flip anywhere. `tests/test_augment.py` proves it: a left-bright image stays left-bright through 512 random warps.
- Geometry: rotation ±15°, zoom ±15%, shear, shift, mild perspective, with edge pixels extended (not mirrored). Random person-box jitter.
- Appearance: brightness, contrast, saturation, gamma, colour cast, 10% greyscale (night/IR cameras).
- Degradation: blur, noise, low-resolution-then-upscaled, JPEG artefacts, small random erasing.
- Each image gets its own random parameters. `--aug light|none` is there for ablations.

### 3. Pretrained EfficientNet-B0, custom CNN kept as baseline
`training/train.py`.
- EfficientNet-B0 (ImageNet), 224px. Stage 1 trains only the new head. Stage 2 fine-tunes everything with BatchNorm frozen, AdamW, cosine decay, label smoothing 0.1, early stopping on validation loss.
- The head has a 256-d `embedding` layer and a 10-way `probs` output, the same contract the app already uses, so no app model-loading changes were needed. Preprocessing is inside the model, input stays 0..255.
- `--model both` (default) trains the CNN first, then EfficientNet, on identical splits and pipeline, and writes `comparison.md`.
- **The CNN is a reconstruction.** The original notebook isn't in the repo, so I rebuilt it from the README (4 blocks, 96px, from scratch, no pretrained weights). Layer widths (32/64/128/256, two convs per block) are my guess. Its numbers won't exactly match the README's 49.5%.
- Export is TFLite with fp16 weights (about 9 MB). The script checks the TFLite output against Keras and warns if they disagree.

### 4. Person cropping
`person_crop.py` (shared by training, calibration and the app, so there is no crop skew).
- A TFLite SSD-style detector (default: the COCO SSD-MobileNet v1 model from download.tensorflow.org, downloaded by the script; the MediaPipe EfficientDet/SSD files output raw anchors and are not supported) finds people. The largest confident person is kept, grown by 20% per side, with the aspect ratio clamped to 3:4 to 4:3, then resized to the model input.
- No person found: the full frame is used. Training does exactly the same, so the model has seen that case.
- Detection runs once over the dataset and is cached in `person_boxes.json`. Training then jitters the box randomly.
- Guard rails, since I couldn't test the real detector file: the person class id is auto-detected from State Farm images (override with `--person_class_id`), output tensors are matched by shape not position, and the run **aborts** if a person is found in under 50% of images. `person_detection_report.json` shows the rate per class; check `c7` (reaching behind) and `c9` (passenger).
- Known limit: the largest person is assumed to be the driver. A big passenger in frame can win.

### 5. Recalibrated rejection thresholds
`training/calibration.py`, evaluated with the app's own `gating.decide`.
- Calibration scores come from the **exported TFLite model through the app's preprocessing**, not from Keras, so what's calibrated is what's deployed.
- Reference bank: 150 training embeddings per class (1500 total).
- Distance gate: the 99th percentile of State Farm validation distances (plus the 95th percentile of real-photo distances if you supply them). If you supply non-driver images it is tightened so at most 5% of them get in (`--max_far`).
- Per-class confidence gates: the lowest confidence giving at least 90% precision on at least 25 validation predictions. A class that can't reach it gets 0.99 and is listed under `low_reliability_classes`. Margin gate: the 5th percentile of margins on correct predictions.
- The hand-written special cases (phone-group vote, safe-driving rescue) are **switched off** in new bundles (`"legacy_heuristics": false`). They were fitted to the old model; re-enable only if you can validate them.
- **The honest limit:** with State Farm validation alone, the script can't know how real photos or unrelated images behave. It says so in `comparison.md`. Supply `--real_dir` (labelled real photos in `c0`..`c9` folders) and `--negatives_dir` (any non-driver photos) for thresholds that mean something. Half of each is held out (by filename hash) and never used for calibration, so the real-photo and false-accept numbers are measured on photos the thresholds never saw.

## App changes
- `gating.py`: the accept/reject logic moved out of `app.py`. A regression test runs the original inline logic side by side with it on 6000 random inputs using the shipped thresholds, and they agree.
- `app.py` loads `models/effb0/` automatically when it exists (or `DRIVERSTATE_BUNDLE`); otherwise it behaves as before. Responses gain an optional `person_crop` field.
- If a bundle expects a detector and the file is missing, the app returns a clear 503 instead of silently skipping the crop.
- `requirements.txt` is unchanged.

## Running it on Colab
```python
# Runtime > Change runtime type > GPU
from google.colab import drive; drive.mount('/content/drive')

# Dataset (accept the competition rules on Kaggle first; upload your kaggle.json)
!pip install -q kaggle
from google.colab import files; files.upload()
!mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
!kaggle competitions download -c state-farm-distracted-driver-detection -p /content
!mkdir -p /content/data && unzip -q /content/state-farm-distracted-driver-detection.zip 'imgs/train/*' driver_imgs_list.csv -d /content/data

# Code + training (images are read from /content, not Drive: Drive is far too slow)
!git clone -b real-photo-robustness https://github.com/MunishAbhiram/driverstate-demo.git
%cd driverstate-demo
!pip install -q -r training/requirements-train.txt
!python training/train.py --data_dir /content/data --out_dir /content/drive/MyDrive/driverstate_out \
    --real_dir /content/drive/MyDrive/real_photos --negatives_dir /content/drive/MyDrive/not_drivers
```
Leave out `--real_dir/--negatives_dir` for a first run. Useful variants: `--model effb0` (skip the CNN), `--no_crop`, `--aug light` (ablations). Re-running reuses `splits.json` and `person_boxes.json`. I haven't timed a GPU run; the detector pass over 22k images and the TFLite scoring are CPU-bound.

**Outputs** in `driverstate_out/`: `comparison.md` (headline table), `<model>/metrics.json` (everything, including per-class and per-driver), `<model>/confusion_matrix_test.png`, and `effb0/bundle/`.

**Deploying:** copy `effb0/bundle/` to `models/effb0/` in the repo, commit, redeploy. It contains the model, `rejection_thresholds.json`, `reference_embeddings.npy` and `person_detector.tflite`.

## What to check before trusting it
1. `person_detection_report.json`: detection rate per class.
2. The log line `Keras path ... / Deploy path ...`: a gap of more than a point or two means train and serve preprocessing disagree.
3. `comparison.md`: read "real hold-out acc (all photos)" and "non-driver accepted", not just the accepted-only accuracy, which always looks better.
4. `low_reliability_classes` in `rejection_thresholds.json`.

## Other caveats
- Render's free tier has 0.1 CPU. The detector plus EfficientNet-B0 will be slower per request than the old ensemble. I haven't benchmarked it.
- The detector (COCO SSD-MobileNet v1, from the TensorFlow model zoo) is Apache-2.0 as far as I know; confirm the licence before shipping it in a public repo.
- `README.md` still describes the old MobileNetV2 pipeline, which is the default until a bundle is installed. Update its numbers after you have real results.

## Files
New: `person_crop.py`, `gating.py`, `training/{train,augment,calibration}.py`, `training/requirements-train.txt`, `tests/`, `.gitignore`, this file. Changed: `app.py` (config, crop step, gating call), `README.md` (pointer).
Tests: `pip install pytest` then `pytest tests` (the TensorFlow tests skip themselves if TensorFlow isn't installed).

## Status of the run on real State Farm data

One full run of `--model effb0 --epochs_head 3 --epochs_finetune 8` on a Kaggle T4 (15 / 6 / 5 drivers for train / val / test, no overlap). Everything below is scored through the exported TFLite model and the app's own preprocessing:

| | val | test (5 unseen drivers) |
|---|---|---|
| accuracy | 88.2% | 92.2% |
| macro-F1 | - | 92.2% |
| accepted by the rejection gates | 81.1% | 86.8% |
| accuracy when accepted | 96.5% | 95.8% |

- Person detection found the driver in 99.3% / 98.4% / 98.9% of train / val / test images (person class auto-detected as id 0).
- TFLite vs Keras max probability difference: 0.0023.
- The thresholds were calibrated on State Farm validation only, so the "real hold-out" and "non-driver accepted" columns of `comparison.md` are empty. A first measurement on outside photos is in the next section.
- The custom-CNN baseline was not trained to completion, so there is no CNN comparison number.
- Speed: the per-batch augmentation now runs on the GPU inside the model (`GPUAugment`, switch off with `--no_gpu_aug`). On Kaggle's 2 CPU cores this took an epoch from about 26 minutes to about 1 minute (head stage) / 2 minutes (fine-tune) with the same early accuracy.


## First measurement on photos from outside State Farm (negative result)

The trained EfficientNet-B0 bundle was run through the app's own pipeline (person crop, then the TFLite model, then the gates) on 140 driver-style thumbnails from Google Images (about 14 per search query) and 69 non-driver images (41 Wikimedia Commons photos of landscapes, animals and food, plus 28 empty-car-interior thumbnails from Google Images). A variant that centres a 4:3 crop on the person was also tried; it made no real difference (31 vs 30 accepted).

| on 140 outside driver photos | result |
|---|---|
| top-1 correct at activity-group level (phone = c1 to c4 merged) | 35 / 140 (25%) |
| accepted by the current gates | 31 / 140 (22%) |
| correct, of those accepted | 8 / 31 (26%) |
| non-driver images wrongly accepted | 14 / 69 (20%) |

**Conclusion: the model does not yet generalise to outside photos.** Its 92% test accuracy is on unseen *State Farm* drivers, which share one camera, one car interior and one set of backgrounds. Changing thresholds cannot fix this, because the problem is the predictions themselves and not only the gates. The remaining fix is training data: real photos of the ten activities (even a few hundred) added to training through `--real_dir`, plus non-driver images through `--negatives_dir`, then re-calibrating.

Caveats on this measurement: labels come from the search query, not from a person checking each image, so some are wrong (cartoons, photos taken from outside the car); left- and right-hand classes are merged; the thumbnails are small (about 230 x 170 px); n is small. Treat the numbers as indicative, not as a benchmark. The measurement script is not committed.


## Fine-tuning on real photos (the bundle now in `models/effb0/`)

What was done: starting from the State Farm weights, the backbone was fine-tuned (BatchNorm frozen, AdamW, learning rate 3e-5, 30 epochs, the strong no-flip augmentation) on about 410 Google Images thumbnails plus 20 State Farm photos repeated 3 times. Google photos only carry a group label (the four phone classes are one group), so the loss is `-log(sum of probability over the allowed classes)`. Reference embeddings and thresholds were rebuilt from the training photos (embedding distance 0.18, confidence 0.5, margin 0.2, hair and makeup 0.7).

Held out, never trained on: 40 Google photos (4 per query, different ranks from the training ones) and 10 State Farm photos. Measured through the app's own `/api/analyse` route:

| | before | after |
|---|---|---|
| 40 held-out Google photos, group-level top-1 (no gates) | 10% | 62.5% |
| of those, accepted by the gates / correct | not measured | 24 / 17 |
| 55 non-driver images wrongly accepted | 14 of 69 earlier | 2 / 55 |
| 10 held-out State Farm photos, accepted / correct | 9 correct | 9 / 8 |

Caveats: the labels come from the search query and are noisy; the test set is small (40), so a single photo moves the number by 2.5 points; the thresholds were tuned on the same small set, so the accept/reject numbers are optimistic; the two sets are small thumbnails, not full-size photos. A full-size stock photo of a woman on the phone is still rejected as unclear, so the claim is "better on some outside photos", not "works on any photo". "Reaching behind" received no Google training photos (the search results were not usable), so it still relies on State Farm only. The next fix is more, and human-checked, real photos.
