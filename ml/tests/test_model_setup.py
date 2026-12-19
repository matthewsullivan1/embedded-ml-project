import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from launch_coach import resolve_board
from model_bundle import verify_bytes
from ml.training.train_vision import LABELS, load_sessions, session_preprocessing
from ml.scripts.capture_vision import LABELS as CAPTURE_LABELS


def test_demo_camera_matches_five_class_export():
    import re
    root = Path(__file__).resolve().parents[2]
    models = root / "ml/artifacts/vision_atique_fixed_v2"
    export = (models / "vision.tflite").read_bytes()
    report = json.loads((models / "report.json").read_text())
    assert tuple(report["labels"]) == tuple(LABELS)
    assert hashlib.sha256(export).hexdigest() == report["model_sha256"]
    header = (root / "vision_firmware/include/vision_model_data.h").read_text()
    assert '#define VISION_MODEL_PREPROCESSING "rgb565240-gray96-v1"' in header
    assert bytes(int(x, 16) for x in re.findall(r"0x([0-9a-f]{2})", header)) == export


def test_board_identity_rejects_missing_or_ambiguous_devices():
    ports = [SimpleNamespace(device="/dev/cu.first", serial_number="AA:BB:CC")]
    assert resolve_board("aa-bb-cc", ports) == "/dev/cu.first"
    with pytest.raises(ValueError):
        resolve_board("other", ports)
    with pytest.raises(ValueError):
        resolve_board("aa:bb:cc", ports + ports)


def test_artifact_verification_rejects_changed_or_truncated_bytes():
    raw = b"model bytes"
    spec = dict(path="model.tflite", bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    verify_bytes(raw, spec)
    for changed in (raw[:-1], b"Model bytes"):
        with pytest.raises(ValueError, match="checksum"):
            verify_bytes(changed, spec)


def test_preprocessing_provenance_cannot_mix_or_be_guessed(tmp_path):
    for name, version in (("old", "native-gray96-v1"), ("new", "rgb565240-gray96-v1")):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "session.json").write_text(json.dumps({"preprocessing": version}))
    assert session_preprocessing(tmp_path, ["new"]) == "rgb565240-gray96-v1"
    with pytest.raises(ValueError, match="different"):
        session_preprocessing(tmp_path, ["old", "new"])
    with pytest.raises(ValueError, match="Missing"):
        session_preprocessing(tmp_path, ["unrecorded"])
    with pytest.raises(ValueError, match="directory names"):
        session_preprocessing(tmp_path, ["../elsewhere"])


def test_looking_down_is_captured_and_trained_as_fifth_board_class(tmp_path):
    from PIL import Image
    assert CAPTURE_LABELS == LABELS
    assert LABELS == ("front_facing", "arms_crossed", "turned_away", "unknown", "looking_down")
    header = (Path(__file__).resolve().parents[2] / "vision_firmware/include/VisionModel.h").read_text()
    assert "kMaxClasses = 5" in header and '"looking_down"' in header
    for label in LABELS:
        folder = tmp_path / "session" / label
        folder.mkdir(parents=True)
        for n in range(5):
            Image.new("L", (96, 96), n).save(folder / f"{n}.png")
    images, classes = load_sessions(tmp_path, ["session"])
    assert images.shape == (25, 96, 96, 1)
    assert (classes == 4).sum() == 5


def _session(root, name, labels, n=5):
    from PIL import Image
    for label in labels:
        folder = root / name / label
        folder.mkdir(parents=True)
        for i in range(n):
            Image.new("L", (96, 96), i).save(folder / f"{i}.png")


def test_missing_session_rejected_even_with_all_labels(tmp_path):
    _session(tmp_path, "complete", LABELS)
    with pytest.raises(ValueError, match="missing_session"):
        load_sessions(tmp_path, ["complete", "missing_session"])


def test_sessions_may_cover_some_classes_if_the_set_covers_all(tmp_path):
    # Atique's sessions have 4 classes; Mari's standing sessions have 2.
    _session(tmp_path, "four", LABELS[:4])
    _session(tmp_path, "two", ("front_facing", "looking_down"))
    images, classes = load_sessions(tmp_path, ["four", "two"])
    assert images.shape[0] == 30 and (classes == 4).sum() == 5
    with pytest.raises(ValueError, match="looking_down"):
        load_sessions(tmp_path, ["four"])              # a class missing from the whole set
    assert load_sessions(tmp_path, ["four"], require_all=False)[0].shape[0] == 20  # test sets may
    _session(tmp_path, "thin", ("looking_down",), n=2)
    with pytest.raises(ValueError, match="at least 5"):
        load_sessions(tmp_path, ["four", "thin"])


def test_widen_keeps_old_class_weights_and_adds_new_ones():
    import numpy as np
    from ml.training.train_vision import widen
    old_kernel, old_bias = np.ones((16, 4)), np.arange(4.0)
    new_kernel, new_bias = np.zeros((16, 5)), np.full(5, -1.0)
    kernel, bias = widen([old_kernel, old_bias], [new_kernel, new_bias])
    assert (kernel[:, :4] == 1).all() and (kernel[:, 4] == 0).all()
    assert list(bias) == [0, 1, 2, 3, -1]
    same = [np.full((3, 3), 2.0)]
    assert (widen(same, [np.zeros((3, 3))])[0] == 2).all()
    with pytest.raises(ValueError):
        widen([np.ones((8, 4))], [np.zeros((16, 5))])  # incompatible layer
