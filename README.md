# DriverState

DriverState is an academic 10-class image classification prototype for State Farm's distracted driver dataset. Its main classifier is a custom CNN trained from random initialization. It is not a certified driver-monitoring or safety system.

## Current status

The 10-class custom CNN has been trained from scratch and evaluated. The app screens image quality, classifier confidence and ambiguity, and distance from a reference bank built from the supplied training photos. It now rejects the synthetic random-noise image that previously passed. The reference check is calibrated on known driver photos; without labeled invalid examples, its false-acceptance rate on unrelated images remains unknown. This prototype must not be used for safety decisions.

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

### Recorded run (2026-12-11)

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

The app serves the compact LiteRT/TFLite export. That artifact scored **47.8%** test accuracy, **46.8%** macro F1, and **47.1%** weighted F1. Its confidence, margin, and nearest-reference feature-distance rule was calibrated to reject 4.9% of validation driver photos; on held-out valid drivers it rejected 4.5%, with 49.2% accuracy among accepted images. These valid-image rejection figures do not measure false acceptance of invalid images.

### Input screening

The notebook exports a 256-feature LiteRT representation and calibrates a nearest-reference check using only training and validation driver photos. It stores normalized training features in `models/driverstate_reference_embeddings.npy` and calibrated settings in `models/rejection_thresholds.json`. Validation retention is 95.1%; held-out valid-driver rejection is 4.5%. One synthetic random-noise image that had previously been misclassified is now rejected with the message “Can’t proceed with this image.” The model also predicts `c9` (talking to passenger) unreliably: only 30.7% of validation images predicted as `c9` were actually labeled `c9`. The app now abstains on that class and asks for a clearer image instead of returning a passenger-conversation label. This also means genuine `c9` cases are not classified for now. These checks improve screening but do not prove image contents. There are no labeled invalid examples, so false acceptance of landscapes, animals, passengers, or other unrelated images remains unmeasured; unusual invalid images may still pass.

## Run the web app

The app uses `models/driverstate_cnn.tflite`, `models/driverstate_reference_embeddings.npy`, and the calibrated settings in `models/rejection_thresholds.json`. The notebook exports these alongside the `.keras` model.

```bash
python app.py
```

Open `http://127.0.0.1:5000`. On a production host use `gunicorn --bind 0.0.0.0:$PORT app:app`. Optional environment variables: `DRIVERSTATE_MODEL`, `DRIVERSTATE_THRESHOLDS`, `DRIVERSTATE_IMAGE_SIZE`, `DRIVERSTATE_CONFIDENCE_THRESHOLD`, and `DRIVERSTATE_MARGIN_THRESHOLD`, and `DRIVERSTATE_REFERENCE_EMBEDDINGS`. The notebook-calibrated thresholds are saved in `models/rejection_thresholds.json`.

## Deployment

The public demo is available at https://driverstate-demo.onrender.com.  As checked on 2026-12-11, Render offers free Python web services with 512 MB RAM and 0.1 CPU; they spin down after 15 minutes idle, take about a minute to restart, and lose local filesystem changes when they stop or redeploy. The Flask app uses LiteRT rather than loading TensorFlow at inference, making the free plan more practical; benchmark cold start and inference once deployed. Hugging Face Spaces requires a paid plan for new Docker/Gradio compute Spaces (the ZeroGPU exception does not fit this Flask app). See [Render compute plans](https://render.com/docs/compute-plans), [Render free web services](https://render.com/docs/free), and [Hugging Face Spaces overview](https://huggingface.co/docs/hub/en/spaces-overview). This remains a research demo with unmeasured invalid-image false acceptance.

## Label order

`c0` Safe driving; `c1` Texting – right hand; `c2` Talking on phone – right hand; `c3` Texting – left hand; `c4` Talking on phone – left hand; `c5` Operating the radio; `c6` Drinking; `c7` Reaching behind; `c8` Hair and makeup; `c9` Talking to passenger.
