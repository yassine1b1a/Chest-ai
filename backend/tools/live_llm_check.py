"""Live smoke test of the text-only reviewers against YOUR provider. Run it yourself: it needs your key, which this repo never stores.

    $env:CHEST_LLM_URL   = "https://<provider>/v1/chat/completions"
    $env:CHEST_LLM_MODEL = "<model name>"
    $env:CHEST_LLM_TOKEN = "<your key>"
    backend\\.venv\\Scripts\\python.exe backend\\tools\\live_llm_check.py

It builds a synthetic evidence packet (no image, no real case), runs the three reviewers through the same validators the API uses, and prints what each
accepted or rejected. A model that is rejected often is a poor fit for this job: try another, do not loosen the validators.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import load_settings                                     # noqa: E402
from app.llm import build_llm                                            # noqa: E402
from app.main import create_app                                          # noqa: E402


def main() -> int:
    s = load_settings()
    try:
        llm = build_llm(s)
    except ValueError as e:
        print(f"configuration refused: {e}")
        return 2
    if llm is None:
        print("CHEST_LLM_URL is not set: nothing to check.")
        return 2
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    import io

    import numpy as np
    from fastapi.testclient import TestClient
    from PIL import Image

    from conftest import FakeRegistry
    from app.config import Settings

    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(1).integers(0, 255, (200, 200, 3), dtype=np.uint8)).save(buf, "PNG")
    with TestClient(create_app(FakeRegistry(ct_probs=(0.02, 0.98)), Settings(models_dir=Path("none")), llm=llm)) as c:
        r = c.post("/v1/case?review=true", files={"ct": ("synthetic.png", buf.getvalue(), "image/png")})
    body = r.json()
    rv = body.get("review") or {}
    print(f"model={rv.get('model')}  status={rv.get('status')}  (synthetic case, fake classifier: this tests the reviewers, not any medical result)")
    for a in rv.get("agents", []):
        print(f"\n[{a['agent']}] {a['status']}" + (f" - {a['note']}" if a.get("note") else ""))
        if a.get("summary"):
            print("  summary:", a["summary"])
        for it in a["items"]:
            print(f"  {it['severity'].upper():8s} {it['text']}  {it['cites']}")
    print("\nsent to the model:", json.dumps(rv.get("sent_to_model", {}))[:300], "...")
    return 0 if rv.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
