import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from launch_coach import resolve_board
from model_bundle import verify_bytes
from ml.training.train_vision import session_preprocessing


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
