# Deploying Chest AI privately

```
Browser ──(site password)──► Vercel: Next.js ──(X-API-Key + HF token, server-side)──► Hugging Face PRIVATE Space: FastAPI + models
```
Nothing is public: the site asks for a password, the backend Space is private and also demands an API key. Neither secret reaches the browser.
**Do not make this public yet.** The CT model mislabels some images from other sources (it called visibly abnormal external scans "Normal").

## 0. Generate three secrets (keep them in a password manager)
```powershell
function New-Secret { $b = New-Object byte[] 24; [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($b); [Convert]::ToBase64String($b).TrimEnd("=").Replace("+","-").Replace("/","_") }
New-Secret   # -> CHEST_API_KEY (backend) = BACKEND_API_KEY (frontend), run once
New-Secret   # -> SITE_PASSWORD
```

## 1. Backend: private Hugging Face Space
1. Build the folder (checks that all 7 model/guard files exist, copies code + weights):
   ```powershell
   .\deploy\build-space.ps1
   ```
   Output: `deploy\dist\space` (about 44 MB).
2. huggingface.co → **New Space** → SDK **Docker** → Visibility **Private** → name it e.g. `chest-ai-backend`.
3. Space **Settings → Variables and secrets → New secret**: `CHEST_API_KEY` = the first secret.
   (Optional later: `CHEST_REPORT_BACKEND=medgemma`, `CHEST_MEDGEMMA_URL`, `CHEST_MEDGEMMA_TOKEN`. Leave unset for the template reports.)
4. Push the folder (needs `git` + `git-lfs`; use a **write** access token as the password):
   ```powershell
   git lfs install
   git clone https://huggingface.co/spaces/<your-user>/chest-ai-backend hf-space
   Copy-Item .\deploy\dist\space\* .\hf-space -Recurse -Force; Copy-Item .\deploy\dist\space\.gitattributes .\hf-space -Force
   cd hf-space; git add -A; git commit -m "Deploy backend"; git push
   ```
5. Wait for the build (first build installs PyTorch, several minutes). The Space is up when `…/health` answers
   `{"status":"ok","models_loaded":["ct","histology"]}`. A private Space needs the header `Authorization: Bearer <HF token>` even for `/health`.
6. Create a **read** access token (Settings → Access Tokens) -> this is `HF_TOKEN` for step 2. Direct URL of the Space: Space menu (⋮) →
   *Embed this Space* → *Direct URL*, e.g. `https://<user>-chest-ai-backend.hf.space`.

Free CPU Spaces sleep after inactivity: the first request after a pause takes a minute while the container and models load.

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
  instead (health, key checks and hidden docs all behaved) and the production Next.js build. A first Space build may need a small fix.
- Real Hugging Face and Vercel behaviour (cold-start time, timeouts, the private-Space token header) has not been exercised.
- Free-tier limits change; check the current Space hardware and Vercel function duration before relying on them.

## Rotating or removing access
Change `SITE_PASSWORD` in Vercel and redeploy to log everyone out. Change `CHEST_API_KEY` on the Space and `BACKEND_API_KEY` on Vercel together.
To take the system offline: pause the Space and remove the Vercel deployment.
