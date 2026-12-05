import json
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from sklearn.model_selection import train_test_split

from preprocessing.features import extract_features


def load_config(path: Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def load_audio(path: Path, target_rate: int = 16000) -> np.ndarray:
    samples, sample_rate = sf.read(path, dtype="float32")

    # Convert stereo (2 channels) to mono (1 channel)
    if samples.ndim > 1:
        samples = np.mean(samples, axis=1)

    # Resample to 16,000 Hz if recorded at another sample rate
    if sample_rate != target_rate:
        divisor = gcd(sample_rate, target_rate)
        samples = resample_poly(
            samples,
            target_rate // divisor,
            sample_rate // divisor,
        )

    # Convert to 16-bit integers (-32768 to 32767), matching the ESP32 mic
    samples = np.clip(
        np.round(samples * 32768.0),
        -32768,
        32767,
    ).astype(np.int16)

    return samples


def slice_or_pad(samples: np.ndarray, target_samples: int) -> list[np.ndarray]:
    if len(samples) < target_samples:
        needed = target_samples - len(samples)
        pad_left = needed // 2
        pad_right = needed - pad_left
        padded = np.pad(samples, (pad_left, pad_right), mode="constant")
        return [padded]

    clips = []
    for start in range(0, len(samples) - target_samples + 1, target_samples):
        clips.append(samples[start : start + target_samples])
    return clips


def load_dataset(
    raw_dir: Path,
    audio_config: dict,
    model_config: dict,
) -> tuple[np.ndarray, np.ndarray]:
    sample_rate = audio_config["sample_rate"]
    frame_size = audio_config["frame_size"]
    hop_size = audio_config["hop_size"]
    obs_frames = audio_config["observation_frames"]

    # Exact samples needed to produce 50 MFCC frames (16,160 samples)
    target_samples = (obs_frames - 1) * hop_size + frame_size

    features_list = []
    labels_list = []

    for label_index, class_name in enumerate(model_config["classes"]):
        class_dir = raw_dir / class_name
        if not class_dir.exists():
            continue

        for wav_path in sorted(class_dir.glob("*.wav")):
            samples = load_audio(wav_path, target_rate=sample_rate)
            clips = slice_or_pad(samples, target_samples)

            for clip in clips:
                mfcc = extract_features(
                    clip,
                    sample_rate=sample_rate,
                    frame_size=frame_size,
                    hop_size=hop_size,
                    fft_size=audio_config["fft_size"],
                    num_mel_filters=audio_config["num_mel_filters"],
                    num_mfcc=audio_config["num_mfcc"],
                    alpha=audio_config["preemphasis_alpha"],
                )
                features_list.append(mfcc)
                labels_list.append(label_index)

    if not features_list:
        raise ValueError(f"No .wav files found in {raw_dir}")

    # Shape becomes (num_clips, 50, 13, 1)
    X = np.array(features_list, dtype=np.float32)[..., np.newaxis]
    y = np.array(labels_list, dtype=np.int32)
    return X, y


def split_dataset(
    X: np.ndarray,
    y: np.ndarray,
    model_config: dict,
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    seed = model_config["random_seed"]
    train_split = model_config["train_split"]
    val_split = model_config["val_split"]
    test_split = model_config["test_split"]

    # First split: train vs (val + test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        train_size=train_split,
        random_state=seed,
        stratify=y,
    )

    # Second split: divide the leftover pile into val and test
    test_ratio = test_split / (val_split + test_split)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=test_ratio,
        random_state=seed,
        stratify=y_temp,
    )

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)