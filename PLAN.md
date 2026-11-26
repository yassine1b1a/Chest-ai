# Chest AI — Full Plan

Scope: **chest/lung only** (CT + H&E histology). Training and data processing run on
Kaggle/Colab (GPU), NOT on this machine. This repo = frontend + backend only.

## 0. Principles
1. Reliability first (models + JSON contract), then agents/cloud, then UI.
2. A supervised classifier produces the diagnosis. MedGemma (generative) only
   *explains* and writes the structured report. The notebook we studied let
   MedGemma classify by prompt alone: 53% accuracy, 87% deferral. Not shippable.
3. Research prototype, not a medical device. Keep the disclaimer + human review.

## 1. Datasets (verify with the audit script, do not trust these numbers)
| Dataset | Use | Expected structure |
|---|---|---|
| Chest CT-Scan images | CT classifier | `Data/{train,valid,test}/<class>`; 4 classes: adenocarcinoma, large.cell.carcinoma, squamous.cell.carcinoma, normal; roughly 1,000 images total (small!) |
| LC25000 (lung part only) | Histology classifier | `lung_image_sets/{lung_aca,lung_n,lung_scc}`; 5,000 each, 768x768, no train/test split. Drop the colon folders |

Known risks to check in the audit:
- **LC25000 is augmented from ~250 originals per class.** Random splits leak
  near-duplicates, which inflates every metric. Cluster by perceptual hash and use
  group-aware splits.
- **CT set is tiny and class-imbalanced** (large-cell is the smallest). Duplicate/near-duplicate
  slices from the same patient may span train/valid/test.
- **CT and histology are NOT from the same patient.** Cross-modal "agreement"
  is therefore not clinically meaningful. Treat them as two independent models; fusion is
  a demo feature only, labeled as such.
- Each dataset has different classes (CT has large-cell, histology doesn't). Do not force one label space.

## 2. Training protocol (Kaggle/Colab) — `training/audit_and_cv.py`
1. **Audit**: counts per split/class, corrupt files, image sizes/modes, cross-split
   duplicates (dHash), imbalance ratio. Output `audit.json`.
2. **Hold out a final test set first** (group-aware, never touched until the end).
3. **Repeated StratifiedGroupKFold** (5 folds x 3 seeds) on the rest. Groups = duplicate clusters.
4. **Models** (per modality, same protocol): fine-tune a pretrained backbone
   (ConvNeXt-Tiny / EfficientNet-B0; optional MedSigLIP/MedGemma-embedding linear probe as comparison).
5. **Anti-bias**: class-weighted loss or balanced sampler, label smoothing, selection by **macro-F1** (not accuracy).
6. **Anti over/underfitting**: augmentation (flip/rotate/color jitter, no heavy crops on CT), early stopping,
   weight decay, small LR for the backbone, track train-vs-val gap per fold.
7. **Stability gate** (must pass to ship):
   - macro-F1 mean >= 0.90 and std across folds <= 0.03
   - per-class precision AND recall >= 0.85 (no class left behind)
   - train-val macro-F1 gap <= 0.05
   - ECE <= 0.05 after temperature scaling
   - performance on the held-out test within 1 std of CV mean
8. Report: per-class P/R/F1 table, confusion matrix, reliability diagram, fold variance.
9. Export: best config retrained on all non-test data -> ONNX / safetensors + `labels.json` + model card.

## 3. Model hosting decision
| Option | Verdict |
|---|---|
| Hugging Face Hub (private model repo) | **Yes**: weights, model card, versioning. |
| HF Inference Endpoints (GPU) or Modal / RunPod serverless | **Yes** for the inference API; scale-to-zero keeps cost down. |
| Classifier on CPU (ONNX Runtime) in our backend | **Yes**: small CNNs run fine on CPU; fastest path to a reliable v1. |
| MedGemma-4B for report generation | Use hosted GPU endpoint (4-bit ~3 GB). Gated: accept Google terms, store `HF_TOKEN` as a secret. |
| Fine-tuning MedGemma itself | Not now. Only if the report quality is insufficient. |

## 4. JSON contract (single source of truth)
- Define schemas once (JSON Schema / Pydantic in backend, Zod generated for frontend).
- Request: `{case_id, modality: "ct"|"histology", image (multipart), options}`.
- Classifier output: `{modality, label (enum), probs {label: float}, confidence, model_version}`.
- Report output (MedGemma): `{summary, findings[], differential[], uncertainty_flags[], recommended_next_steps[], disclaimer}`.
- Enforce with **constrained decoding** (guided JSON via `outlines` / vLLM `guided_json`), then
  Pydantic validation, then 1 retry, then fallback to a template report from classifier outputs. Never return unvalidated text.
- Contract tests: golden fixtures, malformed-input fuzzing, schema-version field.

## 5. Prompt improvements
- The classifier's probabilities are **injected** into the prompt; MedGemma explains, it does not decide.
- Closed label set, enum-only fields, temperature 0, short system role + few-shot per modality
  that includes normal AND each cancer type (balanced).
- Ban vague phrases through the schema (no free-text "diagnosis" field at all).
- Oncology step: guideline-grounded (RAG over NCCN/ESMO summaries we are licensed to use), runs only after
  human sign-off, and always labeled "decision support".

## 6. Phases
1. **Reliability (now)**: audit -> CV -> stability gate -> model card. Deliverable: signed-off metrics.
2. **Backend/agents/cloud**: FastAPI (or Next.js route handlers + Python inference service), job queue
   (Redis + worker) for long GPU calls, Postgres (cases, results, audit log), S3/R2 for images,
   auth (e.g. NextAuth/Clerk), rate limiting, structured logging + tracing, config-driven consensus thresholds.
3. **UI/UX (Next.js + Tailwind + shadcn/ui)**: upload case, live job status (SSE), per-modality result card
   with confidence badge, probability bars, explanation, human-review queue, PDF/JSON export, dark mode.
   Performance: server components, streaming, image optimization, edge caching for static,
   React Query for polling, Lighthouse budget in CI.
4. **Hardening**: PHI handling (no real patient data without compliance review), disclaimers,
   monitoring for drift, per-class metric dashboards.

## 7. Open decisions for you
- Where to run training: Kaggle (free T4/P100) vs Colab vs rented GPU?
- Backend language: Python FastAPI (recommended, same stack as models) vs Node-only?
- "Generative" scope: I read it as "the system writes the explanations/reports". If you meant a
  generative *image* component (e.g., synthetic augmentation to fix class imbalance), tell me.
