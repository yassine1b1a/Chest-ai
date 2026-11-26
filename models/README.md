# models/

Trained weights are intentionally **not** in git. This folder must contain (copy them from the Colab run, see `training/chest_ai_colab.ipynb`):

| File | What |
|---|---|
| `model_ct.pt`, `labels_ct.json`, `ood_ct.npz` | CT classifier, label/temperature metadata, out-of-distribution guard |
| `model_hist.pt`, `labels_hist.json`, `ood_hist.npz` | histology classifier, metadata, guard |
| `input_limits.json` | texture-check limits (blank/smooth image rejection) |

They are a matched set: never mix files from two different training runs. Deployment copies them into the private Hugging Face Space (`deploy/build-space.ps1`).
