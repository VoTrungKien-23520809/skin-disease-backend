# Derma | Skin Disease Backend

FastAPI inference service for [Derma Mobile](https://github.com/VoTrungKien-23520809/skin-disease-mobile), a graduation thesis project at the University of Information Technology, VNU-HCM. The client uploads one image and selects the acquisition mode. The server returns three ranked predictions, a confidence indicator, a Vietnamese recommendation and, on request, a Grad-CAM overlay.

The complete project is split into three repositories:

| Repository | Contents |
| --- | --- |
| [skin-disease-mobile](https://github.com/VoTrungKien-23520809/skin-disease-mobile) | Android app (Kotlin Multiplatform, Compose) |
| **skin-disease-backend** (this repository) | FastAPI service with the two DINOv2 models and Grad-CAM |
| [skin-disease-research](https://github.com/VoTrungKien-23520809/skin-disease-research) | Notebooks, experiment results and evaluation scripts |

**Research use only.** Neither classifier has a healthy-skin class. The input check described below catches most unrelated images but not healthy skin. Its outputs cannot establish or rule out a diagnosis. Use synthetic or authorized, de-identified inputs.

## Models

| Query parameter | Expected input | Backbone and classifier | Output |
| --- | --- | --- | --- |
| `mode=clinical` (default) | Close-up clinical photograph | DINOv2-Base at 392 px (NB70) with an RBF SVM (NB72) | 23 DermNet groups |
| `mode=dermoscopy` | Dermoscopic image | DINOv2-Base at 448 px with a linear head (NB69) | 7 HAM10000 classes |

The API applies EXIF orientation, converts to RGB, resizes the shorter side, center-crops and normalizes the image. Clinical ranking follows SVM votes. Display scores use temperature-scaled continuous support. If the two disagree on the first class, the API marks the result as uncertain. Dermoscopy averages softmax scores from the original and horizontally flipped views.

Grad-CAM targets the predicted class on the original view, using the last transformer block's first normalization layer. It differentiates the continuous SVM score for clinical photographs and the class logit for dermoscopy. The overlay indicates model sensitivity, not a lesion boundary.

## Input check

A linear head on the pooled backbone features decides whether an upload looks like a skin photograph (`clinical`) or a dermoscopic image (`dermoscopy`). The response field `input_check` holds `accepted`, `score`, `title` and `message`. The prediction is still returned, and the app lets the user open it. Without `checkpoints/input_gate.npz` the field is `null`.

Negatives come from COCO val2017. Images were split 50/25/25 into fitting, threshold and test parts. Images linked by lesion, patient, case, SHA-256 or pHash distance up to 4 stay together, and the classifiers' test images were used only for testing. Seventeen COCO close-ups of human skin were removed before fitting. Features are pooled as at inference: one view for `clinical`, the mean of the original and mirrored views for `dermoscopy`. The [training code](https://github.com/VoTrungKien-23520809/skin-disease-research/tree/main/scripts/input_gate) is in the research repository.

| Test images | `clinical` rejected | `dermoscopy` rejected |
| --- | --- | --- |
| Valid: DermNet or HAM10000, not linked to validation | 17 / 3948 (0.43%) | 21 / 1900 (1.11%) |
| Valid: also not linked to classifier training images | 13 / 3540 (0.37%) | 9 / 1202 (0.75%) |
| Valid for `clinical` only: PAD-UFES-20 | 0 / 165 | 156 / 165 (94.5%) |
| Valid for `clinical` only: SCIN | 0 / 132 | 132 / 132 (100%) |
| Unrelated: COCO | 1225 / 1254 (97.7%) | 1253 / 1254 (99.9%) |

The check can reject a real lesion. On the full HAM10000 test set it rejected 22 of 2,003 images, including 3 of 239 melanomas and 3 of 106 basal cell carcinomas. The classifier named all six correctly and raised its cancer alert. The app shows that alert next to the rejection notice.

Healthy skin is accepted on purpose. Screenshots and document scans were too few for a reliable rate (3 of 6 and 20 of 22 rejected in `clinical` mode).

## Run locally

The tested setup uses Windows, Python 3.12, [uv](https://docs.astral.sh/uv/), PyTorch 2.11 and the CUDA 12.8 wheel index. Allow several GB for the environment. With `SKIN_DEVICE=auto`, PyTorch uses CUDA when available and otherwise selects CPU.

### 1. Install dependencies

```powershell
git clone https://github.com/VoTrungKien-23520809/skin-disease-backend.git
cd skin-disease-backend
uv sync --locked --dev
```

### 2. Install the private model bundle

Obtain `Derma-Backend-Models-v0.6.1.zip` from the project maintainer. The weights and regression fixtures are distributed separately from Git. A source checkout alone cannot start the service. No training notebooks or image datasets are required.

From the repository root, adapt the archive path if needed. Skip extraction if the bundle is already installed.

```powershell
Expand-Archive -LiteralPath "$HOME\Downloads\Derma-Backend-Models-v0.6.1.zip" -DestinationPath .
uv run --locked python scripts/verify_models.py --regression
```

The archive contains a single `checkpoints/` directory. The verifier compares its files with `model_manifest.json` using SHA-256. Use the complete matching bundle, including the calibration file, to reproduce the app scores.

```text
checkpoints/
  dermnet/                           # NB70
  ham/                               # NB69
  dermnet_nb72_rbf.npz
  dermnet_nb72_rbf_support_calibration.json
  input_gate.npz                     # input check, both modes
  regression/                        # saved test scores and ordered labels, tests only
```

Each model directory contains `best_model.pt`, `experiment_config.json`, `selection_lock.json` and `test_summary.json`. The summaries supply evaluation metadata. Running the verifier without `--regression` checks only the eleven deployment files.

### 3. Start the API

```powershell
uv run --locked uvicorn skin_disease.api.main:app --app-dir src --host 127.0.0.1 --port 8000
```

Both models load and warm up at startup. Wait for the startup confirmation, then open [Swagger UI](http://127.0.0.1:8000/docs) or run the following command in a second PowerShell window.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Check for `model_loaded = True`, both modes and 30 classes in total. The Android emulator reaches this server at `http://10.0.2.2:8000`. For a USB-connected Android device, use `adb reverse tcp:8000 tcp:8000` and set the debug app URL to `http://127.0.0.1:8000`.

## HTTP interface

| Method | Route | Purpose |
| --- | --- | --- |
| GET | `/` | Service name and documentation links |
| GET | `/health` | Device, loaded models, checkpoint hashes and thresholds |
| GET | `/v1/modes` | Available acquisition modes |
| GET | `/v1/classes` | Ordered class list for the selected mode |
| POST | `/v1/predict` | Predictions without an overlay |
| POST | `/v1/explain` | Predictions plus Grad-CAM, used by the mobile app |

Pass `mode` in the query string and send one multipart field called `file`. JPEG, PNG and WebP are accepted up to 10 MiB by default. Replace the sample paths below with local files.

```powershell
curl.exe -sS -F "file=@sample.jpg;type=image/jpeg" "http://127.0.0.1:8000/v1/predict?mode=clinical"
curl.exe -sS -F "file=@scope.png;type=image/png" "http://127.0.0.1:8000/v1/explain?mode=dermoscopy" -o "$env:TEMP\derma-response.json"
```

The response includes `predicted_group`, `top_predictions`, `model_confidence`, `low_confidence`, `recommendation`, `model` and `inference_ms`. The explanation contains Base64-encoded JPEGs in `preview_base64` and `image_base64`. See [OpenAPI](http://127.0.0.1:8000/openapi.json) for complete schemas.

### Recommendation priority

1. Low confidence (default score below 0.50) or disagreement in clinical ranking produces `see_doctor`.
2. Otherwise a flagged top-three class meeting its threshold produces `see_doctor_soon`. The dermoscopy melanoma threshold is 0.07. Other flagged classes use 0.15.
3. All remaining results receive `reference`. This label does not exclude disease.

These are research display rules. They do not alter the prediction ranking.

## Configuration and tests

See [.env.example](.env.example) for environment variables. Set them in the shell before startup or pass `--env-file .env` to Uvicorn. The default model paths resolve relative to this repository. The manifest verifier checks the standard bundle layout.

```powershell
uv run --locked ruff check src tests scripts
uv run --locked pytest -q -rs
```

The full suite uses both real checkpoints. It covers API responses, the access key, the input check, Grad-CAM, upload validation, alert boundaries, the saved HAM10000 regression and SVM score/gradient parity with scikit-learn. Tests that read the private model files carry the `needs_models` marker. GitHub Actions runs the others inside the Docker image. To run those without the bundle:

```powershell
uv run --locked pytest -q -m "not needs_models"
```

## Hosting

The [Dockerfile](Dockerfile) builds a CPU server that requires an access key. The weights come from a private image or a private repository. See [deploy/README.md](deploy/README.md).

## Scope and privacy

The server is intended for a local demonstration. Without `SKIN_API_KEY` it has no authentication, so keep it on loopback. TLS must come from the host or a proxy. See [deploy/README.md](deploy/README.md) before making it reachable from the internet. The API returns the input filename and image hash, and explanations include image content. Keep response files private. Training datasets, checkpoints, user images and research notebooks are excluded from this repository.

**Author** · Võ Trung Kiên, 23520809 · University of Information Technology
