# Chest AI frontend (Next.js 16)

Upload a chest CT slice or a lung histology patch, get a calibrated class prediction with a human-review flag.
Research prototype, not a medical device.

## How it fits together
```
Browser ──> Next.js (this app) ──> FastAPI backend (../backend) ──> EfficientNet-B0 models (../models)
            /api/predict/[modality]   /v1/predict/{modality}
            /api/health               /health
```
- The browser only talks to this app. The backend URL (`BACKEND_URL`) stays server-side, so there is no CORS and the backend is not exposed.
- `src/lib/contract.ts` mirrors `backend/app/schemas.py` with **strict** zod schemas. The proxy validates the backend's reply
  and the client validates the proxy's reply, so the UI can never render a malformed result. On a mismatch the user sees a
  `bad_gateway` error, not wrong data.
- `tests/fixtures/*.json` are real backend responses; `tests/contract.test.ts` fails if the two contracts drift apart.
  Regenerate them after changing the backend schema (see `backend/README.md`).

## Run (needs Node 20.9+)
```powershell
cd frontend
copy .env.example .env.local     # optional, defaults work for local dev
npm run dev                      # http://localhost:3000   (start the backend on :8000 first)
```
Other scripts: `npm run typecheck`, `npm run lint`, `npm test`, `npm run build`.

## Config (`.env.local`, server-side only)
`BACKEND_URL` (default `http://127.0.0.1:8000`), `MAX_UPLOAD_MB` (10), `UPSTREAM_TIMEOUT_MS` (60000).

## Privacy
Images are sent to the backend, analysed in memory, and never written to disk or a database. The "This session" list lives
in the browser tab's memory only.

## Notes
- This is Next.js 16 with Cache Components enabled: route segment options `runtime`/`dynamic` are not allowed; the API
  routes are dynamic because they make network requests.
- Read `node_modules/next/dist/docs/` before changing framework-level code (APIs differ from older versions).
