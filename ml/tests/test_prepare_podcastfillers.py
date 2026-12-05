import csv
from pathlib import Path

import numpy as np
import soundfile as sf

from training.dataset import load_config
from training.export import convert_to_tflite, sample_balanced, verify_tflite
from training.model import build_model
from training.prepare_podcastfillers import prepare_podcastfillers

ML_DIR = Path(__file__).resolve().parent.parent


def _write_wav(path: Path, sample_rate: int, rng: np.random.Generator) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = rng.uniform(-0.4, 0.4, size=sample_rate).astype(np.float32)
    sf.write(path, audio, sample_rate)


def test_prepare_podcastfillers_preserves_splits_and_shapes(tmp_path):
    audio_config = load_config(ML_DIR / "configs" / "audio.json")
    model_config = load_config(ML_DIR / "configs" / "model.json")
    sr = audio_config["sample_rate"]
    rng = np.random.default_rng(7)

    clip_dir = tmp_path / "audio" / "clip_wav"
    csv_path = tmp_path / "PodcastFillers.csv"

    # (pfID, fullvoc_label, clip_split_subset, episode_split_subset, confidence)
    rows = [
        # Real clips across train / validation / test
        ("00001", "Uh", "train", "train", "0.95"),
        ("00002", "Um", "train", "train", "0.90"),
        ("00003", "Words", "train", "train", "0.85"),
        ("00004", "Repetitions", "train", "train", "0.80"),
        ("00005", "Uh", "validation", "validation", "0.90"),
        ("00006", "Um", "validation", "validation", "0.90"),
        ("00007", "Words", "validation", "validation", "0.90"),
        ("00008", "Uh", "test", "test", "0.90"),
        ("00009", "Um", "test", "test", "0.90"),
        ("00010", "Words", "test", "test", "0.90"),
        # Noise clips live in clip_split_subset="extra" and belong to episode_split_subset
        ("00011", "Noise", "extra", "train", "0.85"),
        ("00012", "Noise", "extra", "validation", "0.85"),
        ("00013", "Noise", "extra", "test", "0.85"),
        # Should be skipped: ignored classes (Music, Breath, Agree) & low confidence
        ("00014", "Music", "train", "train", "1.00"),
        ("00015", "Breath", "train", "train", "1.00"),
        ("00016", "Uh", "train", "train", "0.20"),
        ("00017", "Agree", "train", "train", "1.00"),
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "pfID",
            "clip_name",
            "label_full_vocab",
            "clip_split_subset",
            "episode_split_subset",
            "confidence",
        ])
        for pfid, label, clip_sub, ep_sub, conf in rows:
            clip_name = f"{pfid}.wav"
            writer.writerow([pfid, clip_name, label, clip_sub, ep_sub, conf])
            _write_wav(clip_dir / clip_sub / clip_name, sr, rng)

    out_npz = tmp_path / "podcastfillers_mfcc.npz"
    summary = prepare_podcastfillers(
        csv_path=csv_path,
        clip_wav_dir=clip_dir,
        audio_config=audio_config,
        model_config=model_config,
        output_path=out_npz,
        min_confidence=0.6,
        synthetic_silence_total=20,
    )

    # Synthetic split: 14 train + 3 val + 3 test = 20, plus 1 Noise in each split.
    assert summary["train"] == {"silence": 15, "speech": 2, "uh": 1, "um": 1}
    assert summary["val"] == {"silence": 4, "speech": 1, "uh": 1, "um": 1}
    assert summary["test"] == {"silence": 4, "speech": 1, "uh": 1, "um": 1}

    loaded = np.load(out_npz)
    for split in ("train", "val", "test"):
        X_s = loaded[f"X_{split}"]
        y_s = loaded[f"y_{split}"]
        assert X_s.ndim == 4
        assert X_s.shape[1:] == (50, 13, 1)
        assert X_s.dtype == np.float32
        assert np.all(np.isfinite(X_s))
        assert y_s.dtype == np.int32
        assert set(y_s.tolist()) == {0, 1, 2, 3}


def test_train_and_export_with_npz(tmp_path):
    rng = np.random.default_rng(123)
    X_train = rng.normal(size=(20, 50, 13, 1)).astype(np.float32)
    y_train = np.tile(np.arange(4, dtype=np.int32), 5)
    X_val = rng.normal(size=(8, 50, 13, 1)).astype(np.float32)
    y_val = np.tile(np.arange(4, dtype=np.int32), 2)
    X_test = rng.normal(size=(8, 50, 13, 1)).astype(np.float32)
    y_test = np.tile(np.arange(4, dtype=np.int32), 2)

    npz_path = tmp_path / "data.npz"
    np.savez_compressed(
        npz_path,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )

    loaded = np.load(npz_path)
    calibration = sample_balanced(loaded["X_train"], loaded["y_train"], total_samples=12)
    assert calibration.shape == (12, 50, 13, 1)

    model = build_model((50, 13, 1), num_classes=4)
    tflite_bytes = convert_to_tflite(model, calibration)

    tflite_path = tmp_path / "model.tflite"
    tflite_path.write_bytes(tflite_bytes)
    probs = verify_tflite(tflite_path, loaded["X_test"][:1], expected_num_classes=4)

    assert probs.shape == (4,)
    assert np.all(np.isfinite(probs))
    assert abs(float(np.sum(probs)) - 1.0) < 1e-2
