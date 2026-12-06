# models/

Trained weights are intentionally **not** in git (see `.gitignore`: this README is the only tracked file here). The folder must contain:

| File | What | Where it comes from |
|---|---|---|
| `dino_head_ct.npz`, `dino_head_ct.json` | CT linear head (standardisation, coefficients, threshold), kNN guard reference, metadata | exported by `training/dino_final.ipynb` (built by `training/build_dino_final_notebook.py`), run in Colab |
| `ct_window_probe.npz`, `ct_window_probe.json` | CT window check: lung window or not (linear head on the same embedding). Built by `training/window_probe.py` from the TCIA multi-window set; without it `input_check.window` is `unchecked`. |
| `dino_subtype_ct.npz`, `dino_subtype_ct.json` (**optional**) | CT subtype hint head (adenocarcinoma / large cell / squamous): standardisation, coefficients, temperature, metadata incl. `provisional` | exported by `training/dino_subtype.ipynb` (group-aware CV on the Kaggle cancer slices). Both files or neither; absent = the app has no subtype hint |
| `dinov2-base/` (`config.json`, `preprocessor_config.json`, `model.safetensors` 346 MB, `README.md`, `PINNED_REVISION.txt`) | frozen DINOv2 encoder snapshot, `facebook/dinov2-base` at commit `f9e44c814b77203eaa57a6bdbbd535f21ede1415` | one-time download, command below |
| `input_limits.json` | texture-check limits (blank/smooth image rejection) | `training/chest_ai_colab.ipynb` (`build_ood.py:texture_limits`) |
| `model_hist.pt`, `labels_hist.json`, `ood_hist.npz` | histology classifier, metadata, guard | `training/chest_ai_colab.ipynb` |

**Subtype head and `provisional`.** The subtype head can only be checked inside the Kaggle dataset (no outside data with subtype labels exists), so its accuracy on other scans is unknown. `"provisional": true` in `dino_subtype_ct.json` marks a stand-in trained on a small local sample (the file currently here: 261 local images, no validation). A provisional head is for local testing only and must be replaced by the `training/dino_subtype.ipynb` export before any other use. It must come from the same encoder revision as the detector head.

No longer used (you can delete them; the deploy script does not copy them): `model_ct.pt`, `labels_ct.json`, `ood_ct.npz` (the old 4-class CT model).

## Fetch the encoder snapshot once (needs network; not done by the app)
```powershell
cd backend
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('facebook/dinov2-base', revision='f9e44c814b77203eaa57a6bdbbd535f21ede1415', local_dir='../models/dinov2-base', allow_patterns=['config.json','preprocessor_config.json','model.safetensors','README.md'])"
Set-Content ../models/PINNED_REVISION.tmp f9e44c814b77203eaa57a6bdbbd535f21ede1415; Move-Item ../models/PINNED_REVISION.tmp ../models/dinov2-base/PINNED_REVISION.txt -Force
```
(`huggingface_hub` is installed with `transformers`.) The `.cache` folder it creates inside `dinov2-base/` is not needed and is skipped by `deploy/build-space.ps1`.
**Licence:** Apache-2.0 at this commit, but that Hugging Face repo has had a CC BY-NC period in its history. Re-read the licence text at the pinned commit (the snapshot's `README.md`) before any commercial use.

The CT head and the encoder are a matched set (the head was fitted on this encoder's embeddings: same revision, same preprocessing). Never mix files from two different training runs. Deployment copies everything into the private Hugging Face Space (`deploy/build-space.ps1`); the app then runs with `HF_HUB_OFFLINE=1` and reads the snapshot via `CHEST_DINO_PATH`.