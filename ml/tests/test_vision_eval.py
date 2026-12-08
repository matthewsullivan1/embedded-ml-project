import json
import subprocess
import sys
from pathlib import Path

from ml.training.train_vision import SUPPORTED_MICRO_OPS
ROOT = Path(__file__).resolve().parents[2]


def test_supported_micro_ops_match_firmware_resolver():
    cpp = (ROOT / "vision_firmware/src/VisionModel.cpp").read_text()
    expected_calls = {
        "CONV_2D": "AddConv2D",
        "DEPTHWISE_CONV_2D": "AddDepthwiseConv2D",
        "MAX_POOL_2D": "AddMaxPool2D",
        "MEAN": "AddMean",
        "FULLY_CONNECTED": "AddFullyConnected",
        "SOFTMAX": "AddSoftmax",
        "RESHAPE": "AddReshape",
        "QUANTIZE": "AddQuantize",
    }
    assert set(expected_calls) == SUPPORTED_MICRO_OPS
    for call in expected_calls.values():
        assert f"resolver.{call}()" in cpp


def test_eval_vision_rejects_session_overlap_and_hash_mismatch(tmp_path):
    model = tmp_path / "vision.tflite"
    model.write_bytes(b"fake-model-bytes")
    report = {
        "labels": ["front_facing", "arms_crossed", "turned_away", "unknown"],
        "train_sessions": ["s_train"],
        "validation_sessions": ["s_val"],
        "model_sha256": "0" * 64,
    }
    (tmp_path / "report.json").write_text(json.dumps(report))

    overlap = subprocess.run(
        [
            sys.executable, "-m", "ml.training.eval_vision",
            "--model", str(model), "--data", str(tmp_path),
            "--test", "s_train", "--output", str(tmp_path / "out.json"),
        ],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert overlap.returncode != 0
    assert "overlap" in overlap.stderr.lower()

    mismatch = subprocess.run(
        [
            sys.executable, "-m", "ml.training.eval_vision",
            "--model", str(model), "--data", str(tmp_path),
            "--test", "s_test", "--output", str(tmp_path / "out.json"),
        ],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert mismatch.returncode != 0
    assert "match" in mismatch.stderr.lower()
