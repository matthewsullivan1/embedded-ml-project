import numpy as np

from training.export import convert_to_tflite, verify_tflite, write_c_header
from training.model import build_model, build_multitask_model


def test_write_c_header(tmp_path):
    header_path = tmp_path / "model_data.h"
    payload = b"\x01\x02\xab\xff"

    write_c_header(
        tflite_bytes=payload,
        output_path=header_path,
        classes=["silence", "speech", "uh", "um"],
        input_shape=(50, 13, 1),
    )

    text = header_path.read_text(encoding="utf-8")
    assert "#pragma once" in text
    assert "alignas(16)" in text
    assert "g_model_data" in text
    assert "g_model_data_len" in text
    assert "0x01, 0x02, 0xab, 0xff" in text


def test_convert_and_verify_tflite(tmp_path):
    rng = np.random.default_rng(42)
    calibration = rng.normal(size=(10, 50, 13, 1)).astype(np.float32)
    model = build_model((50, 13, 1), num_classes=4)

    tflite_bytes = convert_to_tflite(model, calibration)
    assert len(tflite_bytes) > 0
    assert len(tflite_bytes) < 150000

    tflite_path = tmp_path / "model.tflite"
    tflite_path.write_bytes(tflite_bytes)

    probs = verify_tflite(
        tflite_path,
        calibration[:1],
        expected_num_classes=4,
        expected_embedding_dim=64,
    )
    assert probs.shape == (4,)
    assert np.all(np.isfinite(probs))
    assert abs(float(np.sum(probs)) - 1.0) < 1e-2


def test_convert_and_verify_multitask_tflite(tmp_path):
    rng = np.random.default_rng(7)
    calibration = rng.normal(size=(10, 50, 13, 1)).astype(np.float32)
    model = build_multitask_model((50, 13, 1), num_classes=4)

    tflite_bytes = convert_to_tflite(model, calibration)
    assert len(tflite_bytes) > 0
    assert len(tflite_bytes) < 160000

    tflite_path = tmp_path / "multitask.tflite"
    tflite_path.write_bytes(tflite_bytes)

    probs = verify_tflite(
        tflite_path,
        calibration[:1],
        expected_num_classes=4,
        expected_embedding_dim=64,
        expect_prefiller=True,
    )
    assert probs.shape == (4,)
    assert np.all(np.isfinite(probs))
    assert abs(float(np.sum(probs)) - 1.0) < 1e-2
