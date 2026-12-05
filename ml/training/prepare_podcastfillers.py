import argparse
import csv
from pathlib import Path

import numpy as np

from preprocessing.features import extract_features
from training.dataset import load_audio, load_config, slice_or_pad

ML_DIR = Path(__file__).resolve().parent.parent

# Map PodcastFillers label_full_vocab values to our 4 target classes in model.json.
# Excluded: Agree ("uh-huh"/"mm-hmm"), Music, Laughter, Breath, Overlap, etc.
LABEL_MAP = {
    "Noise": "silence",
    "Words": "speech",
    "Repetitions": "speech",
    "Uh": "uh",
    "Um": "um",
}

SPLIT_MAP = {
    "train": "train",
    "validation": "val",
    "test": "test",
}


def _extract_clip_mfcc(clip: np.ndarray, audio_config: dict) -> np.ndarray:
    """Run the repo's MFCC extractor on one fixed-length int16 audio clip."""
    return extract_features(
        clip,
        sample_rate=audio_config["sample_rate"],
        frame_size=audio_config["frame_size"],
        hop_size=audio_config["hop_size"],
        fft_size=audio_config["fft_size"],
        num_mel_filters=audio_config["num_mel_filters"],
        num_mfcc=audio_config["num_mfcc"],
        alpha=audio_config["preemphasis_alpha"],
    )


def generate_synthetic_silence(
    count: int,
    target_samples: int,
    audio_config: dict,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create quiet-room and low-level background hiss MFCC grids for the silence class."""
    obs_frames = audio_config["observation_frames"]
    num_mfcc = audio_config["num_mfcc"]

    if count <= 0:
        return np.empty((0, obs_frames, num_mfcc, 1), dtype=np.float32)

    grids = []
    for _ in range(count):
        # Mix near-zero silence with gentle room noise (int16 std between 0 and 120).
        std = float(rng.uniform(0.0, 120.0))
        noise = rng.normal(loc=0.0, scale=std, size=target_samples)
        samples = np.clip(np.round(noise), -32768, 32767).astype(np.int16)
        mfcc = _extract_clip_mfcc(samples, audio_config)
        grids.append(mfcc)

    return np.array(grids, dtype=np.float32)[..., np.newaxis]


def _cap_split_per_class(
    X: np.ndarray,
    y: np.ndarray,
    limit: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep at most `limit` randomly chosen examples per class in a split."""
    if len(y) == 0:
        return X, y

    kept_indices = []
    for label in sorted(set(y.tolist())):
        idx = np.where(y == label)[0]
        if len(idx) > limit:
            idx = rng.choice(idx, size=limit, replace=False)
        kept_indices.append(idx)

    combined = np.concatenate(kept_indices)
    rng.shuffle(combined)
    return X[combined], y[combined]


def prepare_podcastfillers(
    csv_path: Path,
    clip_wav_dir: Path,
    audio_config: dict,
    model_config: dict,
    output_path: Path,
    min_confidence: float = 0.8,
    max_per_class: int | None = None,
    synthetic_silence_total: int = 3000,
) -> dict:
    """Convert PodcastFillers 1s clips into pre-extracted (50, 13, 1) MFCC splits."""
    classes = model_config["classes"]
    class_to_idx = {name: idx for idx, name in enumerate(classes)}
    rng = np.random.default_rng(model_config["random_seed"])

    sample_rate = audio_config["sample_rate"]
    frame_size = audio_config["frame_size"]
    hop_size = audio_config["hop_size"]
    obs_frames = audio_config["observation_frames"]
    num_mfcc = audio_config["num_mfcc"]
    target_samples = (obs_frames - 1) * hop_size + frame_size

    split_features = {"train": [], "val": [], "test": []}
    split_labels = {"train": [], "val": [], "test": []}
    processed_count = 0

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_label = row.get("label_full_vocab") or row.get("fullvoc_label", "")
            target_class = LABEL_MAP.get(raw_label)
            if target_class is None or target_class not in class_to_idx:
                continue

            try:
                confidence = float(row.get("confidence", 0.0))
            except ValueError:
                continue
            if confidence < min_confidence:
                continue

            # Preserve episode-level train/validation/test splits to prevent speaker leakage.
            split_key = SPLIT_MAP.get(row.get("episode_split_subset", ""))
            if split_key is None:
                continue

            clip_folder = row.get("clip_split_subset", "")
            clip_name = row.get("clip_name", "")
            wav_path = clip_wav_dir / clip_folder / clip_name
            if not wav_path.exists():
                continue

            samples = load_audio(wav_path, target_rate=sample_rate)
            clips = slice_or_pad(samples, target_samples)
            mfcc = _extract_clip_mfcc(clips[0], audio_config)

            split_features[split_key].append(mfcc)
            split_labels[split_key].append(class_to_idx[target_class])
            processed_count += 1
            if processed_count % 5000 == 0:
                print(f"Processed {processed_count} clips...", flush=True)

    arrays = {}
    for split_key in ("train", "val", "test"):
        if split_features[split_key]:
            X_split = np.array(split_features[split_key], dtype=np.float32)[..., np.newaxis]
            y_split = np.array(split_labels[split_key], dtype=np.int32)
        else:
            X_split = np.empty((0, obs_frames, num_mfcc, 1), dtype=np.float32)
            y_split = np.empty((0,), dtype=np.int32)

        if max_per_class is not None and len(y_split) > 0:
            cap = max_per_class if split_key == "train" else max(1, int(max_per_class * 0.2))
            X_split, y_split = _cap_split_per_class(X_split, y_split, cap, rng)

        arrays[split_key] = (X_split, y_split)

    # Add synthetic quiet-room silence across splits since PodcastFillers only has Noise.
    if synthetic_silence_total > 0 and "silence" in class_to_idx:
        silence_idx = class_to_idx["silence"]
        train_syn = int(round(synthetic_silence_total * 0.70))
        val_syn = int(round(synthetic_silence_total * 0.15))
        test_syn = synthetic_silence_total - train_syn - val_syn
        syn_counts = {"train": train_syn, "val": val_syn, "test": test_syn}

        for split_key, count in syn_counts.items():
            if count <= 0:
                continue
            X_syn = generate_synthetic_silence(count, target_samples, audio_config, rng)
            y_syn = np.full(count, silence_idx, dtype=np.int32)
            X_cur, y_cur = arrays[split_key]
            arrays[split_key] = (
                np.concatenate([X_cur, X_syn], axis=0),
                np.concatenate([y_cur, y_syn], axis=0),
            )

    summary = {}
    for split_key in ("train", "val", "test"):
        X_split, y_split = arrays[split_key]
        if len(y_split) > 0:
            order = rng.permutation(len(y_split))
            X_split = X_split[order]
            y_split = y_split[order]
            arrays[split_key] = (X_split, y_split)

        summary[split_key] = {
            name: int(np.sum(y_split == idx))
            for idx, name in enumerate(classes)
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        X_train=arrays["train"][0],
        y_train=arrays["train"][1],
        X_val=arrays["val"][0],
        y_val=arrays["val"][1],
        X_test=arrays["test"][0],
        y_test=arrays["test"][1],
    )

    print(f"Saved PodcastFillers MFCC dataset to: {output_path}")
    for split_key in ("train", "val", "test"):
        counts_str = ", ".join(f"{k}={v}" for k, v in summary[split_key].items())
        total = sum(summary[split_key].values())
        print(f"  {split_key:<5} ({total:>6} total): {counts_str}")

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Extract PodcastFillers 1s clips into a pre-split MFCC .npz file"
    )
    parser.add_argument(
        "--csv",
        type=Path,
        required=True,
        help="Path to PodcastFillers.csv",
    )
    parser.add_argument(
        "--clip-dir",
        type=Path,
        required=True,
        help="Path to PodcastFillers/audio/clip_wav directory",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ML_DIR / "artifacts" / "podcastfillers_mfcc.npz",
        help="Output .npz path",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.8,
        help="Minimum annotator confidence (0.0 to 1.0)",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Optional cap on training examples per class (val/test capped at 20%%)",
    )
    parser.add_argument(
        "--synthetic-silence",
        type=int,
        default=3000,
        help="Number of synthetic quiet-room silence clips to mix across splits",
    )
    args = parser.parse_args()

    audio_config = load_config(ML_DIR / "configs" / "audio.json")
    model_config = load_config(ML_DIR / "configs" / "model.json")

    prepare_podcastfillers(
        csv_path=args.csv,
        clip_wav_dir=args.clip_dir,
        audio_config=audio_config,
        model_config=model_config,
        output_path=args.out,
        min_confidence=args.min_confidence,
        max_per_class=args.max_per_class,
        synthetic_silence_total=args.synthetic_silence,
    )


if __name__ == "__main__":
    main()
