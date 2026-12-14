# DriverState

DriverState is an academic 10-class image classification prototype for State Farm's distracted driver dataset. Its current classifier blends two fine-tuned MobileNetV2 models. It is not a certified driver-monitoring or safety system.

> **Real-photo robustness branch.** [CHANGES.md](CHANGES.md) describes a retraining pipeline (`training/train.py`: driver-wise split, strong augmentation without flips, pretrained EfficientNet-B0 with the custom CNN as baseline, person cropping, recalibrated rejection thresholds). The sections below describe the original MobileNetV2 ensemble, which stays the default until a `models/effb0/` bundle is installed.

## Current status

The app blends ImageNet-pretrained MobileNetV2 models at 160px and 224px, then applies nearest-reference and confidence gates. Held-out performance is limited, so this remains a research prototype, not a reliable or certified safety system. Some genuine driver photos will be rejected. Unrelated-photo false acceptance is not measured because no invalid-image dataset was provided.

## Dataset

Obtain the State Farm Distracted Driver Detection competition data from Kaggle after signing in and accepting the competition rules. Place the extracted files as `data/imgs/train/c0` … `c9`, with `data/driver_imgs_list.csv` at the root. The notebook checks the dataset layout and driver IDs before training. Preserve the provided labels and source images.

## Setup

Use Python 3.10–3.12 in a clean virtual environment (TensorFlow's supported Python/platform combinations vary; Python 3.15 is not suitable for this pinned setup).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
jupyter notebook training.ipynb
```

The `.keras` model is the training artifact. The notebook also exports a compact, weight-optimized LiteRT/TFLite copy for the Flask app. The app uses LiteRT so it does not load TensorFlow at inference time. On Apple Silicon, `tensorflow-metal==1.2.0` can be installed as an optional training accelerator; it was installed on the training Mac, but TensorFlow did not detect the M5 GPU in that environment, so this run used CPU.

Run notebook cells in order. It audits images, reports class and driver counts, creates group-separated train/validation/test partitions, trains the custom CNN, reports metrics and confusion matrix, and exports `models/driverstate_cnn.keras`. It also exports diagnostics and predictions to `outputs/`. Keep the test split out of all model selection.

#### Original from-scratch CNN baseline (2026-12-11)

**Fine-tuned ensemble (2026-12-12):** A validation-selected 15%/85% probability blend of the 160px and 224px LiteRT models scored 70.8% held-out test accuracy and 69.9% macro F1. With conservative abstention gates, it accepted 47.6% of held-out test images, with 90.8% accuracy among accepted images. Performance is still not reliable enough for safety use.

The supplied archive contained 22,424 labeled training images, all readable with no missing files or duplicate image hashes, and 26 drivers. Class sizes ranged from 1,911 (`c8`) to 2,489 (`c0`). Driver-group splitting produced 13,879 train / 3,567 validation / 4,978 test images (61.9% / 15.9% / 22.2%); no driver appears in more than one split. Whole-driver grouping explains the deviation from the nominal proportions. The four-block CNN used 96×96 inputs, no pretrained weights, no horizontal flips, class weighting, early stopping, and learning-rate reduction. Early stopping selected the validation-loss checkpoint (epoch 7 of 11 completed).

On the held-out drivers, the full Keras model scored **49.5%** accuracy, macro precision **70.9%**, macro recall **50.6%**, macro F1 **48.9%**, weighted precision **72.6%**, weighted recall **49.5%**, and weighted F1 **49.2%**. Per-class test precision / recall / F1:

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| c0 | 62.7% | 16.7% | 26.3% |
| c1 | 44.1% | 87.3% | 58.6% |
| c2 | 90.3% | 38.9% | 54.4% |
| c3 | 98.1% | 68.3% | 80.5% |
| c4 | 100.0% | 20.2% | 33.5% |
| c5 | 98.0% | 73.2% | 83.8% |
| c6 | 62.8% | 50.6% | 56.0% |
| c7 | 95.0% | 7.9% | 14.6% |
| c8 | 38.6% | 74.8% | 50.9% |
| c9 | 19.1% | 68.4% | 29.9% |

Frequent confusions include `c0 → c9` (350), `c4 → c9` (288), and `c7 → c1` (212). This is a meaningful baseline, not balanced performance: `c7` recall is especially poor and the left/right phone classes remain uneven. The figures in `outputs/` show learning curves, the confusion matrix, and examples. Do not describe this model as reliable for safety use.

The app blends the 160px and 224px LiteRT/TFLite exports. On the driver-held-out test split, the blend scored **70.8%** accuracy and **69.9%** macro F1. Conservative validation-calibrated screening accepted **47.6%** of test photos; **90.8%** of accepted photos were classified correctly. Invalid-image false acceptance remains unmeasured.

### Input screening

The app checks image similarity against valid training photos, confidence, top-two margin, blur, and unusually noisy texture. Per-class confidence gates were tightened to 90% validation precision when at least 25 validation examples supported the threshold; the held-out test split was reserved for final reporting. On test, 47.6% of valid photos were accepted and 90.8% of accepted photos were classified correctly. A clear in-dataset photo can still be rejected or misclassified. Corrupt files, unsupported formats, extreme size, blur, and synthetic random noise are rejected in local endpoint checks. No invalid-image dataset was used, so false acceptance of unrelated images remains unmeasured.

## Run the web app

The app uses `models/driverstate_cnn.tflite` (224px), `models/driverstate_aux_160.tflite`, `models/driverstate_reference_embeddings.npy`, and `models/rejection_thresholds.json`. Keep the auxiliary model with the main model; the calibrated blend requires both files.

```bash
python app.py
```

Open `http://127.0.0.1:5000`. On a production host use `gunicorn --bind 0.0.0.0:$PORT app:app`. Optional environment variables: `DRIVERSTATE_MODEL`, `DRIVERSTATE_THRESHOLDS`, `DRIVERSTATE_IMAGE_SIZE`, `DRIVERSTATE_CONFIDENCE_THRESHOLD`, and `DRIVERSTATE_MARGIN_THRESHOLD`, and `DRIVERSTATE_REFERENCE_EMBEDDINGS`. The notebook-calibrated thresholds are saved in `models/rejection_thresholds.json`.

## Deployment

The public demo is available at https://driverstate-demo.onrender.com.  As checked on 2026-12-11, Render offers free Python web services with 512 MB RAM and 0.1 CPU; they spin down after 15 minutes idle, take about a minute to restart, and lose local filesystem changes when they stop or redeploy. The Flask app uses LiteRT rather than loading TensorFlow at inference, making the free plan more practical; benchmark cold start and inference once deployed. Hugging Face Spaces requires a paid plan for new Docker/Gradio compute Spaces (the ZeroGPU exception does not fit this Flask app). See [Render compute plans](https://render.com/docs/compute-plans), [Render free web services](https://render.com/docs/free), and [Hugging Face Spaces overview](https://huggingface.co/docs/hub/en/spaces-overview). This remains a research demo with unmeasured invalid-image false acceptance.

## Label order

`c0` Safe driving; `c1` Texting – right hand; `c2` Talking on phone – right hand; `c3` Texting – left hand; `c4` Talking on phone – left hand; `c5` Operating the radio; `c6` Drinking; `c7` Reaching behind; `c8` Hair and makeup; `c9` Talking to passenger.
