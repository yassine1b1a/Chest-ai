# Chest AI backend (FastAPI)

Serves two models trained/exported in `../training`:
- **CT = malignancy detector** (`onco-ct-dinov2-linear`): frozen DINOv2 (`facebook/dinov2-base`, pinned commit) embeddings -> numpy linear head (labels `normal` / `malignant`) with a kNN out-of-distribution guard (`app/dino.py`). Exported by `training/dino_final.ipynb`. Outside-hospital test (IQ-OTH/NCCD, 300 slices, ~110 cases, trained on Kaggle only): sensitivity 0.91, specificity 0.76, AUC 0.93. Second outside source (2026-12, Lung-PET-CT-Dx DICOM, 25 patients, 598 tumor slices only, no normals): it flagged 7% to 92% of tumor slices depending on tumor type and image window (the windows were chosen by us), so the headline sensitivity is source- and window-dependent. Not validated for clinical use. It does not name a tumor type.
- **CT subtype hint (optional, schema 1.6)**: a second, separate linear head on the same DINOv2 embedding (adenocarcinoma / large cell / squamous), loaded from `dino_subtype_ct.npz` + `.json` if both exist (`app/dino.py:load_subtype`). Two-stage design: the detector is the validated gate; the subtype is an unvalidated hint behind it (see "CT subtype hint" below).
- **Histology** (EfficientNet-B0, 3 classes: adenocarcinoma, normal, squamous cell carcinoma): the only source of a tumor type.
Research prototype, not a medical device.

## Setup (Python 3.12 recommended; PyTorch does not support 3.15 yet)
```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pytest            # contract/API tests use a fake registry; test_real_models.py needs torch + transformers + ../models
uvicorn app.main:app --port 8000
```
Artifacts are read from `../models` (override with `CHEST_MODELS_DIR`): `dino_head_ct.npz` + `dino_head_ct.json`, optionally `dino_subtype_ct.npz` + `dino_subtype_ct.json` (absent = no subtype hint; a malformed file fails startup), the encoder snapshot folder `dinov2-base/`, `input_limits.json`, and for histology `model_hist.pt`, `labels_hist.json`, `ood_hist.npz`. The old CT files (`model_ct.pt`, `labels_ct.json`, `ood_ct.npz`) are no longer used. Startup fails if the CT head is missing (CT is never silently served by another model). The encoder comes from `CHEST_DINO_PATH` or `<models>/dinov2-base`; only if neither exists does it use the Hub id (needs network). Set `HF_HUB_OFFLINE=1` to forbid any download. Requires `transformers` and CPU torch/torchvision. See `../models/README.md`.

## API (schema version 1.6, see `app/schemas.py`)
| Route | Purpose |
|---|---|
| `GET /health` | status + loaded modalities |
| `GET /v1/models` | model info (version = weight-file hash, calibrated flag, temperature) |
| `POST /v1/predict/{ct\|histology}` | multipart field `file` (PNG/JPEG, <= 10 MB, 64..8192 px) |
| `POST /v1/report/{ct\|histology}` | same upload and guards, then a written report (see below) |
| `POST /v1/case` | tumor board: multipart fields `ct` and/or `histology` (at least one), see below |

Every response, success or failure, is validated against a strict Pydantic model. Errors use one envelope:
`{"schema_version","request_id","error":{"code","message"}}`. Each response carries `X-Request-ID`.

Histology predictions return calibrated probabilities (`softmax(logits / T)`), `review_recommended` (confidence < 0.80 or top-2 margin < 0.20).
CT predictions come from the detector: labels `normal` / `malignant`, a `detector` block (`kind: linear_score`, `score`, `threshold`) with the raw linear score, and probabilities that are `sigmoid(score - threshold)` (not calibrated: the response carries `warnings: ["uncalibrated_model"]`).

## CT subtype hint (schema 1.6)
The CT response may carry an optional `subtype` block: `label`, `display_name`, `probabilities` for exactly the three cancer types (sorted descending, summing to 1), `provisional`, `temperature`, `validation` (`in_dataset_only`) and a caveat.
- **When it appears:** only for a CT result the detector flagged `malignant` (and not rejected by the guards), and only if the subtype head files are installed. Never for `normal`, never for histology, never when the files are absent (the field is then simply missing/null). The schema rejects a subtype on a non-malignant result.
- **Two stages, different evidence:** the detector gate is validated on one outside hospital (see above). The subtype head was checked only inside the Kaggle dataset; no outside data with subtype labels exists, so its accuracy on other scans is unknown. We make no claim about its accuracy.
- **`provisional: true`** means the head was trained on a small local sample with no validation (the stand-in file). It must be replaced by the `training/dino_subtype.ipynb` export before any use beyond local testing.
- **Honesty rules:** it is a hint, never a diagnosis. Reports and the tumor board repeat it only with the "not validated outside its dataset" wording, add an `external validation: ct subtype` warning, and say that only histology gives the tumor type; if CT hint and histology differ, histology decides. A written report may mention only the top hint.

## Tumor board (schema 1.4)
`POST /v1/case` runs specialist agents and a chair (`app/agents.py`, deterministic, no model calls of its own):
- **Radiology agent** = the CT detector, **Pathology agent** = the histology classifier, each behind the same upload, texture and out-of-distribution
  guards as `/v1/predict`. A rejected image silences only that agent (it appears as `status: "rejected"` with the reason). If every image is
  rejected the answer is `422 no_usable_input`.
- **Quality agent**: per-agent input check, calibration and certainty, plus a constant `external validation` warning
  (`evidence_level: "internal_only"`: both models were validated on one public dataset each only).
- **Chair** (`build_consensus`): one usable opinion => `single_source`; both agree => `concordant` with the LOWEST of the two confidences
  (never an inflated combined number); both disagree => label `indeterminate`, confidence null, review required. The CT detector reports only normal/malignant; the tumor type comes from the histology model alone.
- The report is generated for the whole case (template, or MedGemma with every usable image; a diagnosis no agent produced is rejected).
- These are rule-based agents around classifiers, not LLM agents. The only language-model step is the optional report.

## Written report (schema 1.3)
`POST /v1/report/{modality}` runs exactly the same upload checks, texture check, model and out-of-distribution guard as `/v1/predict`, then returns
`{analysis, report, report_warnings, report_latency_ms}`. The classifier owns every fact (class, probabilities, review flags, next steps);
a language model may only draft `summary`, `observations` and `limitations`.
- **Default: template** (`CHEST_REPORT_BACKEND=template`): deterministic and offline. Also the fallback.
- **MedGemma** (`CHEST_REPORT_BACKEND=medgemma`): an OpenAI-compatible chat endpoint such as a Hugging Face Inference Endpoint or vLLM
  serving `google/medgemma-4b-it` (a gated model: accept its licence on Hugging Face first). Set `CHEST_MEDGEMMA_URL`
  (`https://.../v1/chat/completions`), `CHEST_MEDGEMMA_TOKEN` (secret), optionally `CHEST_MEDGEMMA_MODEL`, `CHEST_REPORT_TIMEOUT` (45 s).
  The answer must be valid JSON that satisfies the schema and must not name a different diagnosis than the classifier. One repair retry,
  then the template is used and `report_warnings` contains `report_fallback`. Transport errors fall back immediately.
- **Privacy:** with MedGemma enabled the image (metadata stripped, longest side <= 896 px) is sent to that endpoint. The UI generates a report
  only when the user clicks "Generate report". Use an endpoint you control and update your privacy notice. The token is never logged or returned.
- **Status:** the MedGemma client is tested with a fake transport only; it has not been run against a real endpoint yet.

## Text-only AI reviewers (schema 1.7)
`POST /v1/case?review=true` adds three language-model reviewers after the deterministic board: **auditor** (is the evidence overstated?), **skeptic**
(what could make this wrong?) and **chair** (a summary that must state the board's consensus as given). They are optional and off unless you configure a provider.
- **Text only.** They receive a JSON evidence packet (labels, detector score and threshold, flags, quality checks, validation wording), never an image, filename, hash or
  patient data. The exact packet is returned in `review.sent_to_model` so you can audit it.
- **They cannot change the result.** Opinions, quality checks, consensus and report are computed first and are not touched. `text_only` and `cannot_change_result` are schema constants.
- **Their answers are validated in code:** JSON only; every cited field must exist in the packet; every number must come from the packet; no tumor or disease name that is not
  in the packet; no treatment, dosing, staging, survival or prognosis wording and no links; the chair's summary must contain the consensus name. One repair retry, then that reviewer
  is reported as failed. A transport failure skips the remaining reviewers. Status: `ok`, `partial`, `unavailable` or `not_configured`.
- **Provider:** any chat-completions-compatible endpoint. `CHEST_LLM_URL` (https; plain http only for localhost), `CHEST_LLM_MODEL` (required), `CHEST_LLM_TOKEN` (secret, required for remote hosts),
  `CHEST_LLM_TIMEOUT` (60 s per call). A bad configuration stops the server at start. This sends text to the provider you choose; update your privacy notice.
- **Status:** the validators and routes are tested with a scripted fake model (adversarial answers included). It has **not** been run against a real provider by the author: run
  `backend\.venv\Scripts\python.exe backend\tools\live_llm_check.py` with your own key to check your provider and model. The reviewers are language-model output, checked but not validated medically.

## Texture check (schema 1.2)
Blank, solid or smoothly shaded images get very ordinary features, so the out-of-distribution guards below cannot see them. Before the model runs,
the API measures an edge-detail score (mean absolute Laplacian of the grey 256x256 image, `app/preprocess.py:texture_score`).
Below the per-modality limit in `models/input_limits.json` it answers `422 no_image_detail` (not overridable). The limit is half
of the lowest score among all real training images, produced in Colab by `training/build_ood.py:texture_limits`. If the file is
missing the check is off. **Do not deploy without it.**

## Out-of-distribution guards (schema 1.1)
The models always pick a class, so each modality has a guard.
- **CT: kNN guard** on the DINOv2 embedding (`app/dino.py`): distance (1 - mean cosine similarity) of the image's 1536-d embedding (CLS + mean patch token) to its k nearest training embeddings, against a threshold; the reference embeddings, k and the threshold are stored in `models/dino_head_ct.npz`. Built by `training/dino_final.ipynb`.
- **Histology: Mahalanobis guard** on the 1280-d EfficientNet feature vector to the nearest training class mean (`app/ood.py`), statistics in `models/ood_hist.npz`, built in Colab by `training/build_ood.py`.
- Image too far from the training data: `422 out_of_distribution`, no prediction. `?allow_ood=true` overrides it for research
  use; the response then has `input_check.status = "out_of_distribution"` and `review_reasons` contains `out_of_distribution`.
- If `ood_hist.npz` is missing the histology service still runs, but every response carries `input_check.status = "unchecked"` and the warning
  `ood_guard_unavailable`. **Do not deploy without the guard files.**

## CT window check (schema 1.8)
The CT detector's output depends on the CT window, not only on the tumor (2026-12, Lung-PET-CT-Dx: at lung windows it flagged about 80% of tumor-free slices, at mediastinal and wide windows almost nothing, so
"No malignancy flagged" meant little there). Retraining did not fix it (`training/window_robust.ipynb`, gates failed), so the app screens the window instead.
- `models/ct_window_probe.npz` + `.json` (built by `training/window_probe.py`): a linear head on the SAME DINOv2 embedding, "lung window" vs not. `input_check.window` is `lung`, `not_lung` or `unchecked`
  (histology, or no probe file), with `window_probability` and `window_threshold`.
- `not_lung` answers `422 unsuitable_window`, no prediction. `?allow_ood=true` overrides it (same flag as the guard): the response then carries review reason `unsuitable_window`, the board shows a failed
  "CT window" check and the report says the result is unreliable.
- **Evidence is thin:** trained on one source (25 TCIA patients, windows chosen by us). Patient-grouped CV: 100% of lung-window renders pass, 0% of mediastinal and wide renders pass. On the Kaggle test images
  (not used for fitting) 100% of large cell, 98% of adenocarcinoma, 94% of squamous and 72% of normal slices pass; the rest, including many Kaggle normals, really are mediastinal renders. It has NOT been
  checked on any other hospital's CT, so it may wrongly refuse some legitimate lung-window slices. It is a screen, not a measurement.
## Env vars
`CHEST_MODELS_DIR`, `CHEST_DINO_PATH` (local DINOv2 snapshot; default `<models>/dinov2-base`), `CHEST_MAX_UPLOAD_MB` (10), `CHEST_REVIEW_THRESHOLD` (0.80), `CHEST_AMBIGUITY_MARGIN` (0.20),
`CHEST_CORS_ORIGINS` (`http://localhost:3000`), `CHEST_TORCH_THREADS` (2), `CHEST_REPORT_BACKEND` (`template`), `CHEST_MEDGEMMA_URL`,
`CHEST_MEDGEMMA_TOKEN`, `CHEST_MEDGEMMA_MODEL` (`google/medgemma-4b-it`), `CHEST_REPORT_TIMEOUT` (45),
`CHEST_LLM_URL`, `CHEST_LLM_MODEL`, `CHEST_LLM_TOKEN`, `CHEST_LLM_TIMEOUT` (60), `CHEST_LLM_MAX_TOKENS` (2500) for the text-only reviewers (off when the URL is empty),
`CHEST_API_KEY` (when set, every `/v1/*` call needs it as `X-API-Key`, and `/docs` + `/openapi.json` are disabled), `CHEST_RATE_LIMIT_PER_MIN` (60 per client IP, 0 = off).
Standard Hugging Face switches also apply: `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` (set in the Space image). Resources: encoder weights ~350 MB on disk, ~0.11 s per CT image on 2 CPU threads, first start loads in ~8 s.
Deployment: see `../DEPLOY.md`.
