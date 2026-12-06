# Deploying Chest AI privately

```
Browser ──(site password)──► Vercel: Next.js ──(X-API-Key + HF token, server-side)──► Hugging Face PRIVATE Space: FastAPI + models
```
Nothing is public: the site asks for a password, the backend Space is private and also demands an API key. Neither secret reaches the browser.
**Do not make this public yet.** The CT detector is a research prototype: on an outside hospital's data (IQ-OTH/NCCD, 300 slices, ~110 cases; trained on Kaggle only) it reached sensitivity 0.91, specificity 0.76, AUC 0.93. On a second outside source (Lung-PET-CT-Dx DICOM scans, 25 patients, tumor slices only, 2026-12) it flagged only 7% to 92% of tumor slices, depending on tumor type and image window, so the figures are source- and window-dependent. It is not validated for clinical use.

## 0. Generate three secrets (keep them in a password manager)
```powershell
function New-Secret { $b = New-Object byte[] 24; [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($b); [Convert]::ToBase64String($b).TrimEnd("=").Replace("+","-").Replace("/","_") }
New-Secret   # -> CHEST_API_KEY (backend) = BACKEND_API_KEY (frontend), run once
New-Secret   # -> SITE_PASSWORD
```

## 1. Backend: private Hugging Face Space
1. Build the folder. It checks that every required file exists (and stops with the list of missing ones), then copies code + weights:
   ```powershell
   .\deploy\build-space.ps1
   ```
   Output: `deploy\dist\space` (about 356 MB, of which `model.safetensors` is 330 MB). Files shipped in `models\`:

   | File | Role |
   |---|---|
   | `dino_head_ct.npz` + `dino_head_ct.json` | CT linear head, threshold and kNN guard (export of `training/dino_final.ipynb`) |
   | `ct_window_probe.npz` + `ct_window_probe.json` | CT window check (lung window or not), export of `training/window_probe.py`. `deploy/build-space.ps1` requires it: without it the detector would answer mediastinal slices as if they were lung-window ones |
   | `dino_subtype_ct.npz` + `dino_subtype_ct.json` (OPTIONAL) | CT subtype hint head (adenocarcinoma / large cell / squamous), export of `training/dino_subtype.ipynb`. Copied only if BOTH exist; if only one exists the build stops. The script prints `subtype head: included (provisional=...)` or `subtype head: NOT included, the app will have no CT subtype hint` |
   | `dinov2-base\` (`config.json`, `preprocessor_config.json`, `model.safetensors`, `README.md`, `PINNED_REVISION.txt`) | frozen encoder snapshot at the pinned revision (the `.cache` folder is not copied) |
   | `input_limits.json` | texture-check limits (blank/smooth image rejection) |
   | `model_hist.pt`, `labels_hist.json`, `ood_hist.npz` | histology classifier, metadata, guard |

   **About the subtype head.** The CT stage that is validated is the malignant-vs-normal detector (two small outside sources, see above). The subtype head sits behind it and only runs on images the detector flags as malignant. It scored well inside the Kaggle dataset but failed an outside test (2026-12, Lung-PET-CT-Dx, 25 patients: adenocarcinoma 10, squamous 10, large cell 5): it named adenocarcinoma for 24 of 25 patients (macro recall 35.7% vs 33.3% for always guessing adenocarcinoma). It is therefore NOT shipped: build the Space with `deployuild-space.ps1 -NoSubtype`. Histology is the only source of the tumor type.

   Not shipped any more: `model_ct.pt`, `labels_ct.json`, `ood_ct.npz` (the old 4-class CT model). `models\README.md` says where each file comes from.
   `.safetensors` is an LFS rule in `deploy/space/.gitattributes` (the 330 MB file must go through git-lfs).
2. huggingface.co → **New Space** → SDK **Docker** → Visibility **Private** → name it e.g. `chest-ai-backend`.
3. Space **Settings → Variables and secrets → New secret**: `CHEST_API_KEY` = the first secret.
   (Optional later: `CHEST_REPORT_BACKEND=medgemma`, `CHEST_MEDGEMMA_URL`, `CHEST_MEDGEMMA_TOKEN`. Leave unset for the template reports.)
   (Optional: the text-only AI reviewers need `CHEST_LLM_URL`, `CHEST_LLM_MODEL` and the secret `CHEST_LLM_TOKEN`. They send only a text summary of the results to that provider, never an image. Leave unset and the "Add AI reviewers" box shows "not configured". Test your provider first with `backend\tools\live_llm_check.py`.)
4. Push the folder (needs `git` + `git-lfs`; use a **write** access token as the password):
   ```powershell
   git lfs install
   git clone https://huggingface.co/spaces/<your-user>/chest-ai-backend hf-space
   Copy-Item .\deploy\dist\space\* .\hf-space -Recurse -Force; Copy-Item .\deploy\dist\space\.gitattributes .\hf-space -Force
   cd hf-space; git add -A; git commit -m "Deploy backend"; git push
   ```
5. Wait for the build (first build installs transformers and PyTorch and copies ~350 MB of weights, several minutes). The Space is up when `…/health` answers
   `{"status":"ok","models_loaded":["ct","histology"]}` (the schema version is now 1.6). A private Space needs the header `Authorization: Bearer <HF token>` even for `/health`.
6. Create a **read** access token (Settings → Access Tokens) -> this is `HF_TOKEN` for step 2. Direct URL of the Space: Space menu (⋮) →
   *Embed this Space* → *Direct URL*, e.g. `https://<user>-chest-ai-backend.hf.space`.

Free CPU Spaces sleep after inactivity: the first request after a pause takes a minute while the container wakes up.

### What the first request does, memory and latency
- At start the app loads both models (measured here: server answering `/health` about 7 s after launch, then a first CT request in ~0.25 s). The encoder is read from the local snapshot: the image sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and `CHEST_DINO_PATH=/home/user/app/models/dinov2-base`, so nothing is fetched from the Hub at runtime. If the snapshot is missing the loader would fall back to the Hub id, which fails offline: that is intended (fail loudly, never fetch silently).
- Memory: the server process measured ~750 MB resident on Windows (both models loaded, one CT request done). CPU basic (2 vCPU, 16 GB) is enough.
- Latency: ~0.11 s per CT image on 2 CPU threads for the model itself; ~0.25 s per request end to end including upload, checks and JSON.

### DINOv2 licence (re-check before any commercial use)
The encoder is `facebook/dinov2-base` pinned at commit `f9e44c814b77203eaa57a6bdbbd535f21ede1415` (also in `models/dinov2-base/PINNED_REVISION.txt`). At that commit the model card/licence is Apache-2.0.
The same Hugging Face repo has had a period under a CC BY-NC (non-commercial) licence in its history. Pinning protects you from changes, but **before any commercial use re-read the licence text at that exact commit** (model card and LICENSE) and keep a copy; the snapshot's `README.md` is that card. This is not legal advice.

## 2. Frontend: Vercel
Import the `frontend` folder as a project (Root Directory = `frontend`; framework Next.js). Environment variables (Production):

| Name | Value |
|---|---|
| `BACKEND_URL` | the Space's direct URL (no trailing slash) |
| `BACKEND_API_KEY` | same value as the Space's `CHEST_API_KEY` |
| `HF_TOKEN` | the read token from step 1.6 |
| `SITE_PASSWORD` | the second secret (the user name is `board`; set `SITE_USER` to change it) |
| `MAX_UPLOAD_MB` and `NEXT_PUBLIC_MAX_UPLOAD_MB` | `2` (Vercel caps request bodies at ~4.5 MB and a tumor-board case sends two images) |
| `UPSTREAM_TIMEOUT_MS` | `100000` (covers a cold-start Space; also raise the function's max duration if your plan allows) |

Deploy. In production the site refuses to serve (HTTP 503) until `SITE_PASSWORD` is set. That is deliberate.

## 3. Check it
- Open the site: the browser asks for the user name and password. Wrong password -> 401 everywhere, including `/api/*`.
- The status pill shows **Service online** (that is `/api/health` reaching the Space with both secrets).
- Upload a dataset CT image on *Single image*, then try the *Tumor board* tab.

## What protects what
| Layer | Control |
|---|---|
| Site | HTTP Basic password on every page and `/api` route (`frontend/src/proxy.ts`), constant-time compare, fails closed |
| Backend | private Space + `X-API-Key` on every `/v1/*` call + per-IP rate limit (60/min) + no `/docs` or `/openapi.json` |
| Data | images are processed in memory and never stored; with MedGemma enabled the image is sent to that endpoint, so update your privacy notice first |

## Not verified here (do these on first deploy)
- The Docker image was **not built** on this machine (no Docker). I ran the exact assembled folder with the same environment variables
  instead (health, key checks and a CT prediction all behaved) and the production Next.js build. A first Space build may need a small fix.
- The Dockerfile's `pip install -r requirements.txt` (which now includes `transformers`) followed by the CPU torch wheels, and git-lfs handling of the 330 MB `model.safetensors` on push, were not exercised. `HF_HUB_OFFLINE=1` was set in the local run and the encoder was loaded from the local folder, but network access was not blocked at OS level, so zero outbound traffic was not proven.
- Memory and latency figures are from a Windows desktop, not from a Space's CPU basic hardware; the ~8 s load time is a local estimate.
- Real Hugging Face and Vercel behaviour (cold-start time, timeouts, the private-Space token header) has not been exercised.
- Free-tier limits change; check the current Space hardware and Vercel function duration before relying on them.

## Rotating or removing access
Change `SITE_PASSWORD` in Vercel and redeploy to log everyone out. Change `CHEST_API_KEY` on the Space and `BACKEND_API_KEY` on Vercel together.
To take the system offline: pause the Space and remove the Vercel deployment.
