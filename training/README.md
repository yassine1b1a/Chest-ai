# training/

Everything here runs on **Google Colab** (GPU), never on the app machine. Notebooks are generated from the scripts so they cannot drift:

| Notebook (generated) | Builder | Purpose |
|---|---|---|
| `chest_ai_colab.ipynb` | `python training/build_notebook.py` | Full pipeline: audit, leakage-safe CV, calibration, final test, out-of-distribution guard, texture limits. Produces the histology files in `models/` (`model_hist.pt`, `labels_hist.json`, `ood_hist.npz`) and `input_limits.json`; its CT outputs (`model_ct.pt`, `labels_ct.json`, `ood_ct.npz`) are superseded by `dino_final.ipynb`. |
| `embedding_comparison.ipynb` | `python training/build_embed_notebook.py` | Do frozen foundation-model embeddings (DINOv2, BiomedCLIP, MedSigLIP) generalise better than the shipped EfficientNet? Measures CV, robustness to image-style shifts, your own labelled outside images, and guard quality. |
| `dino_final.ipynb` | `python training/build_dino_final_notebook.py` | **CT candidate**: frozen DINOv2 + linear head (malignant vs normal). Leave-one-source-out evidence, robustness to image shifts, final head on both sources, kNN out-of-distribution guard, optional third source, PASS/FAIL gates, and an export (`dino_head_ct.npz/json`) the backend loads: this is the source of the CT head in `models/` (the encoder snapshot is fetched separately, see `models/README.md`). |
| `dino_subtype.ipynb` | `python training/build_dino_subtype_notebook.py` | **CT subtype hint** (adenocarcinoma / large cell / squamous) behind the detector: linear head on the cached DINOv2 embeddings of the cancer slices. Group-aware CV, temperature, held-out test, shuffled-label sanity probe, gates, and an export (`dino_subtype_ct.npz/json`, `provisional=false`) read by `backend/app/dino.py` `load_subtype`. Checkable only inside Kaggle (no patient ids, no outside subtype labels): a hint, never a diagnosis. |
| `lung_masking.ipynb` | `python training/build_lung_masking_notebook.py` | What does the CT model look at? Occlusion probes on the Kaggle and outside-hospital data, body/lung masking quality sheets, and whether masking improves frozen-encoder transfer across hospitals. |
| `cross_source.ipynb` | `python training/build_cross_source_notebook.py` | Train on one hospital, test on the other: per-domain standardisation, CORAL, few-shot threshold recalibration. |
| `multisource.ipynb` | `python training/build_multisource_notebook.py` | Fine-tuning with strong augmentation (incl. noise), source-balanced sampling and leave-one-source-out evaluation. |

| Script | What |
|---|---|
| `audit_and_cv.py` | dataset audit, duplicate grouping, held-out test set, repeated stratified-group folds |
| `regroup_hist.py` | histology re-grouping by feature similarity (the dataset is ~20x augmented copies) |
| `train_cv.py` | cross-validated fine-tuning, stability gate, temperature calibration, final test |
| `build_ood.py` | out-of-distribution guard statistics and texture limits |
| `embed_compare.py` | encoders, frozen-embedding heads, robustness shifts, outside-image test, ranking |
| `dino_final.py` | numpy-only linear head, source-balanced fit, leave-one-source-out, robustness, kNN guard, third-source check, export/load |
| `dino_subtype.py` | 3-class cancer-subtype logistic head, group-aware CV, temperature, held-out test, export/load (numpy files the backend reads) |
| `lung_mask.py` | label-free body / lung-hull masking of windowed CT slices (default = body outline, which cannot cut a tumor; the lung hull can, measure only) |
| `shortcut_probe.py` | occlusion probes for any model: whole image vs outside-the-patient only vs inside only, shuffled patches, blur |
| `cross_source.py`, `train_multisource.py` | leave-one-source-out studies (frozen features / fine-tuning) |

## Outside-image ("canary") set
Put images with **true labels** you trust in `MyDrive/chest_ai/canary/` with a `labels.csv` (`file,label,modality`). They are only ever used to
evaluate, never to train. This is the one measurement that tells you whether a change really generalises beyond the Kaggle datasets.
Do not commit them to git (`test/` and `canary/` are ignored: patient images and dataset licences).
