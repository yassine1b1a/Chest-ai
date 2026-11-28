"""app/dino.py: linear head, kNN guard, artifact loading/refusals, encoder resolution, detector wiring (all with a FAKE embedder: no torch)."""
import json

import numpy as np
import pytest
from PIL import Image

from app.dino import (EMBED_DIM, DetectorArtifacts, DinoDetector, KnnGuard, LinearHead, _l2, load_artifacts,
                      resolve_encoder_source)

RNG = np.random.default_rng(7)


def _unit(n, d=EMBED_DIM, seed=0):
    v = np.random.default_rng(seed).normal(size=(n, d)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _head(seed=1, intercept=0.3, threshold=0.1):
    r = np.random.default_rng(seed)
    return LinearHead(mean=r.normal(0, 0.01, EMBED_DIM), scale=r.uniform(0.01, 0.05, EMBED_DIM), coef=r.normal(size=EMBED_DIM),
                      intercept=intercept, threshold=threshold)


# ---------------------------------------------------------------- LinearHead
def test_linear_head_score_equals_the_explicit_numpy_formula():
    h, e = _head(), RNG.normal(size=EMBED_DIM) * 5.0   # unnormalised on purpose: the head must L2-normalise first
    expected = float(((e / np.linalg.norm(e) - h.mean) / h.scale) @ h.coef + h.intercept)
    assert h.score(e) == pytest.approx(expected, rel=1e-9, abs=1e-9)


def test_linear_head_is_scale_invariant_and_returns_a_python_float():
    h, e = _head(), RNG.normal(size=EMBED_DIM)
    assert isinstance(h.score(e), float)
    assert h.score(e) == pytest.approx(h.score(e * 123.0), abs=1e-9)   # L2 normalisation removes the magnitude


def test_linear_head_intercept_shifts_the_score_one_for_one():
    e = RNG.normal(size=EMBED_DIM)
    a, b = _head(intercept=0.0), _head(intercept=2.5)
    assert b.score(e) - a.score(e) == pytest.approx(2.5, abs=1e-9)


# ---------------------------------------------------------------- KnnGuard
def test_knn_guard_score_is_one_minus_mean_of_the_top_k_cosine_similarities():
    ref, q = _unit(40, seed=3), RNG.normal(size=EMBED_DIM).astype(np.float32)
    g = KnnGuard(ref, k=5, threshold=0.5)
    sims = np.sort(ref @ (q / np.linalg.norm(q)))[::-1]
    assert g.score(q) == pytest.approx(1.0 - sims[:5].mean(), abs=1e-6)


def test_knn_guard_score_of_a_reference_vector_is_small_and_far_vectors_are_larger():
    ref = _unit(30, seed=4)
    g = KnnGuard(ref, k=1, threshold=0.2)
    assert g.score(ref[7]) == pytest.approx(0.0, abs=1e-5)           # nearest neighbour is itself
    far = -ref[7]                                                     # opposite direction
    assert g.score(far) > g.score(ref[7]) and g.score(far) > 0.2


def test_knn_guard_is_ood_is_strictly_above_the_threshold():
    g = KnnGuard(_unit(10), k=3, threshold=0.4)
    assert g.is_ood(0.4000001) and not g.is_ood(0.4) and not g.is_ood(0.0)


def test_knn_guard_is_scale_invariant():
    ref, q = _unit(20, seed=5), RNG.normal(size=EMBED_DIM)
    g = KnnGuard(ref, k=4, threshold=0.5)
    assert g.score(q) == pytest.approx(g.score(q * 50), abs=1e-5)


# ---------------------------------------------------------------- load_artifacts
def _write(tmp, *, mean=None, scale=None, coef=None, intercept=0.25, threshold=0.0, guard_ref=None, guard_threshold=0.3, guard_k=5,
           classes=("normal", "malignant"), stem="dino_head_ct", skip_json=False, skip_npz=False):
    arrays = dict(
        mean=np.zeros(EMBED_DIM) if mean is None else mean,
        scale=np.ones(EMBED_DIM) if scale is None else scale,
        coef=np.full(EMBED_DIM, 0.01) if coef is None else coef,
        intercept=intercept, threshold=threshold,
        guard_ref=_unit(20, seed=9) if guard_ref is None else guard_ref,
        guard_threshold=guard_threshold, guard_k=guard_k)
    if not skip_npz:
        np.savez(tmp / f"{stem}.npz", **arrays)
    if not skip_json:
        (tmp / f"{stem}.json").write_text(json.dumps({"classes": list(classes), "note": "test"}), encoding="utf-8")
    return tmp


def test_load_artifacts_happy_path(tmp_path):
    ref = np.random.default_rng(11).normal(size=(20, EMBED_DIM)).astype(np.float32)   # NOT normalised: the loader must normalise it
    _write(tmp_path, guard_ref=ref, intercept=0.5, threshold=0.2, guard_threshold=0.31, guard_k=4)
    art = load_artifacts(tmp_path)
    assert isinstance(art, DetectorArtifacts)
    assert art.head.intercept == 0.5 and art.head.threshold == 0.2 and art.head.coef.shape == (EMBED_DIM,)
    assert art.guard.k == 4 and art.guard.threshold == pytest.approx(0.31) and art.guard.ref.shape == (20, EMBED_DIM)
    assert np.allclose(np.linalg.norm(art.guard.ref, axis=1), 1.0, atol=1e-5)
    assert art.meta["classes"] == ["normal", "malignant"]
    import hashlib
    assert art.version == hashlib.sha256((tmp_path / "dino_head_ct.npz").read_bytes()).hexdigest()[:12] and len(art.version) == 12


def test_load_artifacts_custom_stem(tmp_path):
    _write(tmp_path, stem="other")
    assert load_artifacts(tmp_path, "other").guard.k == 5


@pytest.mark.parametrize("kw", [dict(skip_json=True), dict(skip_npz=True)])
def test_load_artifacts_refuses_missing_files(tmp_path, kw):
    _write(tmp_path, **kw)
    with pytest.raises(FileNotFoundError, match="dino_head_ct"):
        load_artifacts(tmp_path)


def test_load_artifacts_refuses_an_empty_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_artifacts(tmp_path)


@pytest.mark.parametrize("field", ["mean", "scale", "coef"])
def test_load_artifacts_refuses_a_wrong_vector_length(tmp_path, field):
    _write(tmp_path, **{field: np.ones(EMBED_DIM - 1)})
    with pytest.raises(ValueError, match=field):
        load_artifacts(tmp_path)


@pytest.mark.parametrize("field", ["mean", "scale", "coef"])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_load_artifacts_refuses_non_finite_vectors(tmp_path, field, bad):
    v = np.ones(EMBED_DIM); v[3] = bad
    _write(tmp_path, **{field: v})
    with pytest.raises(ValueError, match=field):
        load_artifacts(tmp_path)


@pytest.mark.parametrize("bad_scale", [0.0, -1.0])
def test_load_artifacts_refuses_a_non_positive_scale(tmp_path, bad_scale):
    s = np.ones(EMBED_DIM); s[10] = bad_scale
    _write(tmp_path, scale=s)
    with pytest.raises(ValueError, match="scale"):
        load_artifacts(tmp_path)


@pytest.mark.parametrize("classes", [["malignant", "normal"], ["normal"], ["normal", "malignant", "benign"], ["adenocarcinoma", "normal"], []])
def test_load_artifacts_refuses_other_class_lists(tmp_path, classes):
    _write(tmp_path, classes=classes)
    with pytest.raises(ValueError, match="classes"):
        load_artifacts(tmp_path)


def test_load_artifacts_refuses_a_malformed_guard_reference(tmp_path):
    cases = {
        "wrong dim": _unit(20, d=EMBED_DIM - 1),
        "1-d": np.ones(EMBED_DIM, dtype=np.float32),
        "too few rows for k": _unit(5),                    # len(ref) must be > k (k=5)
        "non finite": np.where(np.arange(20 * EMBED_DIM).reshape(20, EMBED_DIM) == 5, np.nan, _unit(20)).astype(np.float32),
    }
    for name, ref in cases.items():
        d = tmp_path / name.replace(" ", "_")
        d.mkdir()
        _write(d, guard_ref=ref)
        with pytest.raises(ValueError, match="guard reference"):
            load_artifacts(d)


@pytest.mark.parametrize("kw", [dict(guard_threshold=0.0), dict(guard_threshold=-0.1), dict(guard_threshold=float("nan")), dict(guard_threshold=float("inf")),
                                dict(guard_k=0), dict(intercept=float("nan")), dict(threshold=float("inf"))])
def test_load_artifacts_refuses_malformed_scalars(tmp_path, kw):
    _write(tmp_path, **kw)
    with pytest.raises(ValueError):
        load_artifacts(tmp_path)


# ---------------------------------------------------------------- resolve_encoder_source
def _snapshot(path, revision=None):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text("{}")
    if revision:
        (path / "PINNED_REVISION.txt").write_text(revision + "\n")
    return path


def test_encoder_prefers_the_configured_path_over_the_models_dir(tmp_path):
    cfg = _snapshot(tmp_path / "custom", "abc123")
    _snapshot(tmp_path / "models" / "dinov2-base", "other")
    assert resolve_encoder_source(tmp_path / "models", str(cfg)) == (str(cfg), "abc123")


def test_encoder_falls_back_to_the_models_dir_snapshot(tmp_path):
    snap = _snapshot(tmp_path / "models" / "dinov2-base", "f9e44c")
    assert resolve_encoder_source(tmp_path / "models", "") == (str(snap), "f9e44c")


def test_encoder_skips_a_configured_dir_without_config_json(tmp_path):
    (tmp_path / "empty").mkdir()
    snap = _snapshot(tmp_path / "models" / "dinov2-base")
    assert resolve_encoder_source(tmp_path / "models", str(tmp_path / "empty")) == (str(snap), "local")   # no PINNED_REVISION.txt -> "local"


def test_encoder_uses_the_hub_only_as_a_last_resort_and_says_it_is_not_pinned(tmp_path):
    src, rev = resolve_encoder_source(tmp_path / "nothing", "")
    assert src == "facebook/dinov2-base" and "NOT pinned" in rev
    assert resolve_encoder_source(tmp_path, "", hub_id="x/y")[0] == "x/y"


# ---------------------------------------------------------------- DinoDetector (fake embedder)
def _artifacts(head=None, k=3):
    return DetectorArtifacts(head or _head(), KnnGuard(_unit(10, seed=2), k, 0.3), {"classes": ["normal", "malignant"]}, "abcdef012345")


def test_detector_returns_the_head_score_and_the_embedding():
    emb = np.random.default_rng(5).normal(size=EMBED_DIM).astype(np.float32)
    seen = []

    def embed(img):
        seen.append(img)
        return emb

    art = _artifacts()
    det = DinoDetector(embed, art, "rev1")
    im = Image.new("RGB", (80, 80))
    score, feature = det.infer(im)
    assert seen == [im] and np.array_equal(feature, emb)
    assert score == pytest.approx(art.head.score(emb), abs=1e-12)
    assert det.version == "abcdef012345" and det.encoder_revision == "rev1" and det.head is art.head and det.guard is art.guard


@pytest.mark.parametrize("shape", [(EMBED_DIM - 1,), (1, EMBED_DIM), (768,), (EMBED_DIM, 1)])
def test_detector_refuses_an_embedding_of_the_wrong_shape(shape):
    det = DinoDetector(lambda img: np.zeros(shape, dtype=np.float32), _artifacts())
    with pytest.raises(ValueError, match="embedding has shape"):
        det.infer(Image.new("RGB", (64, 64)))


def test_l2_is_safe_for_the_zero_vector():
    assert np.all(np.isfinite(_l2(np.zeros(4))))
