from pathlib import Path

import numpy as np
import soundfile as sf

from training.dataset import (
    load_config,
    load_dataset,
    slice_or_pad,
    split_dataset,
)

# Start at this test file -> step up to tests/ -> step up to ml/
ML_DIR = Path(__file__).resolve().parent.parent


def test_slice_or_pad_short():
    samples = np.ones(8000, dtype=np.int16)

    clips = slice_or_pad(samples, target_samples=16160)

    assert len(clips) == 1
    assert clips[0].shape == (16160,)
    assert clips[0].dtype == np.int16
    # Zeros on the left and right, ones in the middle
    assert clips[0][0] == 0
    assert clips[0][-1] == 0
    assert clips[0][8080] == 1


def test_slice_or_pad_long():
    samples = np.zeros(35000, dtype=np.int16)
    samples[0] = 7
    samples[16160] = 9

    clips = slice_or_pad(samples, target_samples=16160)

    assert len(clips) == 2
    assert clips[0].shape == (16160,)
    assert clips[1].shape == (16160,)
    assert clips[0][0] == 7
    assert clips[1][0] == 9


def test_load_dataset_shapes(tmp_path):
    audio_config = load_config(ML_DIR / "configs" / "audio.json")
    model_config = load_config(ML_DIR / "configs" / "model.json")

    sample_rate = audio_config["sample_rate"]
    rng = np.random.default_rng(42)

    # Create 2 tiny fake .wav files in each class folder
    for class_name in model_config["classes"]:
        class_dir = tmp_path / class_name
        class_dir.mkdir()

        for i in range(2):
            fake_audio = rng.uniform(-0.5, 0.5, size=sample_rate).astype(np.float32)
            sf.write(class_dir / f"clip_{i}.wav", fake_audio, sample_rate)

    X, y = load_dataset(tmp_path, audio_config, model_config)

    # 4 classes * 2 files = 8 clips
    assert X.shape == (8, 50, 13, 1)
    assert X.dtype == np.float32
    assert np.all(np.isfinite(X))

    assert y.shape == (8,)
    assert set(y.tolist()) == {0, 1, 2, 3}


def test_split_dataset_keeps_all_classes():
    model_config = load_config(ML_DIR / "configs" / "model.json")

    # 80 fake examples: 20 per class (0, 1, 2, 3)
    X = np.zeros((80, 50, 13, 1), dtype=np.float32)
    y = np.repeat(np.arange(4, dtype=np.int32), 20)

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_dataset(
        X, y, model_config
    )

    assert len(X_train) == 56
    assert len(X_val) == 12
    assert len(X_test) == 12

    # Every pile should have all 4 classes
    assert set(y_train.tolist()) == {0, 1, 2, 3}
    assert set(y_val.tolist()) == {0, 1, 2, 3}
    assert set(y_test.tolist()) == {0, 1, 2, 3}