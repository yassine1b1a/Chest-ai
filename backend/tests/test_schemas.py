import numpy as np
import pytest
from pydantic import ValidationError

from app.config import Settings
from app.inference import make_prediction, softmax
from app.preprocess import to_array
from app.schemas import ClassProbability, Prediction

from conftest import CT_CLASSES, FakeRegistry


def _cp(label, p):
    return ClassProbability(label=label, display_name=label, probability=p)


def test_prediction_rejects_probabilities_not_summing_to_one():
    with pytest.raises(ValidationError):
        Prediction(label="normal", display_name="Normal", confidence=0.6, margin=0.2,
                   probabilities=[_cp("normal", 0.6), _cp("adenocarcinoma", 0.4 - 0.2)])


def test_prediction_rejects_unsorted_or_inconsistent_top():
    with pytest.raises(ValidationError):
        Prediction(label="normal", display_name="Normal", confidence=0.4, margin=0.0,
                   probabilities=[_cp("adenocarcinoma", 0.6), _cp("normal", 0.4)])  # label != top
    with pytest.raises(ValidationError):
        Prediction(label="normal", display_name="Normal", confidence=0.4, margin=0.0,
                   probabilities=[_cp("normal", 0.4), _cp("adenocarcinoma", 0.6)])  # unsorted


def test_prediction_rejects_unknown_label_and_extra_fields():
    with pytest.raises(ValidationError):
        _cp("benign", 0.5)
    with pytest.raises(ValidationError):
        ClassProbability(label="normal", display_name="x", probability=0.5, extra="no")


def test_softmax_temperature_sharpens_when_below_one():
    logits = np.array([2.0, 1.0, 0.0])
    assert softmax(logits, 0.62).max() > softmax(logits, 1.0).max()
    assert abs(softmax(logits, 0.62).sum() - 1.0) < 1e-9


def test_make_prediction_flags_low_confidence_and_ambiguity():
    info = FakeRegistry().info("ct")
    s = Settings()
    confident, reasons = make_prediction(info, np.log(np.array([0.1, 0.9])), s)
    assert reasons == [] and confident.label == "malignant"
    _, reasons = make_prediction(info, np.log(np.array([0.45, 0.55])), s)
    assert set(reasons) == {"low_confidence", "ambiguous_top_two"}


def test_make_prediction_rejects_wrong_logit_count():
    with pytest.raises(ValueError):
        make_prediction(FakeRegistry().info("ct"), np.zeros(3), Settings())
    with pytest.raises(ValueError):
        make_prediction(FakeRegistry().info("histology"), np.zeros(2), Settings())


def test_preprocess_matches_training_formula():
    from PIL import Image
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    arr = to_array(Image.new("RGB", (300, 200), (128, 128, 128)), 256, 224, mean, std)
    assert arr.shape == (3, 224, 224) and arr.dtype == np.float32
    for c in range(3):
        expected = (128 - mean[c] * 255) / (std[c] * 255)
        assert np.allclose(arr[c], expected, atol=1e-4)


def test_input_check_must_be_self_consistent():
    from app.schemas import InputCheck
    assert InputCheck(status="in_distribution", score=10, threshold=20)
    assert InputCheck(status="out_of_distribution", score=30, threshold=20)
    assert InputCheck(status="unchecked")
    for bad in (dict(status="in_distribution", score=30, threshold=20),      # status contradicts score
                dict(status="out_of_distribution", score=10, threshold=20),
                dict(status="in_distribution", score=10),                     # threshold missing
                dict(status="unchecked", score=1.0, threshold=2.0)):          # unchecked must be empty
        with pytest.raises(ValidationError):
            InputCheck(**bad)


def test_mahalanobis_scoring_and_threshold():
    from app.ood import OodStats
    means = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    stats = OodStats(means, np.eye(3), threshold=4.0)
    assert stats.score(np.array([0.0, 0.0, 0.0])) == 0.0
    assert stats.score(np.array([10.0, 1.0, 0.0])) == 1.0          # nearest class mean wins
    assert not stats.is_ood(stats.score(np.array([1.0, 1.0, 0.0])))  # 2 <= 4
    assert stats.is_ood(stats.score(np.array([5.0, 5.0, 5.0])))      # far from both


def test_mahalanobis_respects_the_covariance():
    from app.ood import OodStats
    precision = np.diag([1.0, 100.0])   # second axis is "tight": small moves count a lot
    stats = OodStats(np.zeros((1, 2)), precision, threshold=1.0)
    assert stats.score(np.array([0.5, 0.0])) < stats.score(np.array([0.0, 0.5]))


def test_load_ood_validates_the_file(tmp_path):
    from app.ood import load_ood
    assert load_ood(tmp_path / "missing.npz") is None
    good = tmp_path / "good.npz"; np.savez(good, means=np.zeros((2, 4)), precision=np.eye(4), threshold=5.0)
    assert load_ood(good).means.shape == (2, 4)
    bad = tmp_path / "bad.npz"; np.savez(bad, means=np.zeros((2, 4)), precision=np.eye(3), threshold=5.0)
    with pytest.raises(ValueError):
        load_ood(bad)


def test_canonical_labels_cover_both_models():
    from app.config import CANONICAL_LABELS
    assert set(CT_CLASSES) == {"normal", "malignant"}   # the CT detector is binary; "malignant" is not a training-folder name
    assert CANONICAL_LABELS["normal"] == "normal" and "malignant" not in CANONICAL_LABELS
    assert [CANONICAL_LABELS[c] for c in ["lung_aca", "lung_n", "lung_scc"]] == ["adenocarcinoma", "normal", "squamous_cell_carcinoma"]
