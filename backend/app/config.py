"""Settings and the label vocabulary shared by every modality."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = BACKEND_DIR.parent / "models"

# public modality name -> artifact stem on disk (model_<stem>.pt, labels_<stem>.json). Only histology uses an EfficientNet now:
# CT is the DINOv2 detector (dino_head_ct.npz/json + the pinned encoder), see app/dino.py.
MODALITY_ARTIFACTS = {"histology": "hist"}
DINO_HEAD_STEM = "dino_head_ct"
DINO_HUB_ID = "facebook/dinov2-base"

# training-time class folder names -> canonical, modality-independent label ids
CANONICAL_LABELS = {
    "adenocarcinoma": "adenocarcinoma",
    "large.cell.carcinoma": "large_cell_carcinoma",
    "normal": "normal",
    "squamous.cell.carcinoma": "squamous_cell_carcinoma",
    "lung_aca": "adenocarcinoma",
    "lung_n": "normal",
    "lung_scc": "squamous_cell_carcinoma",
}

DISPLAY_NAMES = {
    "adenocarcinoma": "Adenocarcinoma",
    "large_cell_carcinoma": "Large cell carcinoma",
    "malignant": "Suspicious for malignancy",
    "normal": "Normal",
    "squamous_cell_carcinoma": "Squamous cell carcinoma",
}
# The CT model is a malignancy DETECTOR: "normal" must never read as a clean bill of health, so its wording differs from histology's.
CT_DISPLAY_NAMES = {"malignant": "Suspicious for malignancy", "normal": "No malignancy flagged"}


def display_name(modality: str, label: str) -> str:
    return (CT_DISPLAY_NAMES if modality == "ct" else DISPLAY_NAMES)[label]


@dataclass(frozen=True)
class Settings:
    models_dir: Path = DEFAULT_MODELS_DIR
    max_upload_bytes: int = 10 * 1024 * 1024
    min_side: int = 64
    max_side: int = 8192
    max_pixels: int = 50_000_000
    review_threshold: float = 0.80  # confidence below this -> human review recommended
    ambiguity_margin: float = 0.20  # top1 - top2 below this -> human review recommended
    cors_origins: tuple[str, ...] = ("http://localhost:3000",)
    torch_threads: int = 2
    dino_path: str = ""               # local dir of the pinned DINOv2 snapshot; "" = models_dir/dinov2-base if present, else the Hub id (needs network)
    report_backend: str = "template"  # "template" (offline, default) or "medgemma" (the image is sent to the configured endpoint)
    medgemma_url: str = ""            # OpenAI-compatible chat completions URL, e.g. https://<endpoint>.endpoints.huggingface.cloud/v1/chat/completions
    medgemma_token: str = field(default="", repr=False)  # secret: never logged, never returned
    medgemma_model: str = "google/medgemma-4b-it"
    report_timeout: float = 45.0
    # TEXT-ONLY language-model reviewers of a tumor-board case (auditor / skeptic / chair). Off unless CHEST_LLM_URL is set. They never receive an image.
    llm_url: str = ""                 # chat-completions URL of the provider you choose (https, or http only for localhost)
    llm_token: str = field(default="", repr=False)   # secret: never logged, never returned
    llm_model: str = ""               # required when llm_url is set
    llm_timeout: float = 60.0         # per call; a case makes up to 3 calls (+ one repair retry each)
    llm_max_tokens: int = 2500        # answer budget per call; reasoning models spend part of it on thinking, so keep it generous
    api_key: str = field(default="", repr=False)  # when set, every /v1/* call must send it as X-API-Key (private deployments)
    rate_limit_per_min: int = 60                   # per client IP, /v1/* only; 0 disables


def load_settings() -> Settings:
    env = os.environ
    return Settings(
        models_dir=Path(env.get("CHEST_MODELS_DIR", str(DEFAULT_MODELS_DIR))),
        max_upload_bytes=int(float(env.get("CHEST_MAX_UPLOAD_MB", "10")) * 1024 * 1024),
        review_threshold=float(env.get("CHEST_REVIEW_THRESHOLD", "0.80")),
        ambiguity_margin=float(env.get("CHEST_AMBIGUITY_MARGIN", "0.20")),
        cors_origins=tuple(o.strip() for o in env.get("CHEST_CORS_ORIGINS", "http://localhost:3000").split(",") if o.strip()),
        torch_threads=int(env.get("CHEST_TORCH_THREADS", "2")),
        dino_path=env.get("CHEST_DINO_PATH", "").strip(),
        report_backend=env.get("CHEST_REPORT_BACKEND", "template").strip().lower(),
        medgemma_url=env.get("CHEST_MEDGEMMA_URL", "").strip(),
        medgemma_token=env.get("CHEST_MEDGEMMA_TOKEN", "").strip(),
        medgemma_model=env.get("CHEST_MEDGEMMA_MODEL", "google/medgemma-4b-it").strip(),
        report_timeout=float(env.get("CHEST_REPORT_TIMEOUT", "45")),
        llm_url=env.get("CHEST_LLM_URL", "").strip(),
        llm_token=env.get("CHEST_LLM_TOKEN", "").strip(),
        llm_model=env.get("CHEST_LLM_MODEL", "").strip(),
        llm_timeout=float(env.get("CHEST_LLM_TIMEOUT", "60")),
        llm_max_tokens=int(env.get("CHEST_LLM_MAX_TOKENS", "2500")),
        api_key=env.get("CHEST_API_KEY", "").strip(),
        rate_limit_per_min=int(env.get("CHEST_RATE_LIMIT_PER_MIN", "60")),
    )
