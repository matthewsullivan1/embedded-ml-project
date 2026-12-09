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
