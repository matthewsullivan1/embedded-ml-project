import argparse
import csv
from collections import defaultdict
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from preprocessing.features import extract_features
from training.dataset import load_config, slice_or_pad

ML_DIR = Path(__file__).resolve().parent.parent

FILLER_LABELS = {"Uh", "Um", "You know", "Like", "Other"}
TARGET_FILLERS = {"Uh", "Um"}
SPLIT_MAP = {"train": "train", "validation": "val", "test": "test"}


def _read_window_int16(
    sf_file: sf.SoundFile,
    start_sec: float,
    target_rate: int,
    target_samples: int,
) -> np.ndarray | None:
    src_rate = sf_file.samplerate
    duration_sec = target_samples / float(target_rate)
    src_start = int(round(start_sec * src_rate))
    src_len = int(round(duration_sec * src_rate))
    if src_start < 0 or src_start + src_len > len(sf_file):
        return None

    sf_file.seek(src_start)
    samples = sf_file.read(src_len, dtype="float32", always_2d=False)
    if samples.ndim > 1:
        samples = np.mean(samples, axis=1)
    if src_rate != target_rate:
        div = gcd(src_rate, target_rate)
        samples = resample_poly(samples, target_rate // div, src_rate // div)

    pcm = np.clip(np.round(samples * 32768.0), -32768, 32767).astype(np.int16)
    if len(pcm) < target_samples:
        pcm = slice_or_pad(pcm, target_samples)[0]
    else:
        pcm = pcm[:target_samples]
    return pcm


def _has_filler_in_range(filler_intervals: list[tuple[float, float]], t0: float, t1: float) -> bool:
    for s, e in filler_intervals:
        if e >= t0 and s <= t1:
            return True
    return False


def prepare_prefiller_dataset(
    csv_path: Path,
    episode_wav_dir: Path,
    audio_config: dict,
    model_config: dict,
    output_path: Path,
    lead_gap_sec: float = 0.10,
    min_confidence: float = 0.8,
    max_train_per_class: int = 8000,
) -> dict:
    """Extract real 1.01s windows ending `lead_gap_sec` BEFORE uh/um vs fluent words."""
    rng = np.random.default_rng(model_config["random_seed"])
    sample_rate = audio_config["sample_rate"]
    frame_size = audio_config["frame_size"]
    hop_size = audio_config["hop_size"]
    obs_frames = audio_config["observation_frames"]
    num_mfcc = audio_config["num_mfcc"]
    target_samples = (obs_frames - 1) * hop_size + frame_size
    window_sec = target_samples / float(sample_rate)

    by_episode_rows: dict[tuple[str, str], list[dict]] = defaultdict(list)
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            split_key = SPLIT_MAP.get(row.get("episode_split_subset", ""))
            if split_key is None:
                continue
            ep_name = row.get("podcast_filename", "")
            if not ep_name:
                continue
            by_episode_rows[(split_key, ep_name)].append(row)

    split_X = {"train": [], "val": [], "test": []}
    split_y = {"train": [], "val": [], "test": []}
    ep_folder_map = {"train": "train", "val": "validation", "test": "test"}

    processed_eps = 0
    for (split_key, ep_name), rows in sorted(by_episode_rows.items()):
        wav_path = episode_wav_dir / ep_folder_map[split_key] / f"{ep_name}.wav"
        if not wav_path.exists():
            continue

        filler_intervals = []
        pos_starts = []
        neg_starts = []

        for r in rows:
            lbl = r.get("label_full_vocab") or r.get("fullvoc_label", "")
            try:
                t_start = float(r["event_start_inepisode"])
                t_end = float(r["event_end_inepisode"])
                conf = float(r.get("confidence", 0.0))
            except (KeyError, ValueError):
                continue

            if lbl in FILLER_LABELS:
                filler_intervals.append((t_start, t_end))

            if conf < min_confidence:
                continue

            if lbl in TARGET_FILLERS:
                pos_starts.append(t_start)
            elif lbl == "Words":
                neg_starts.append(t_start)

        try:
            sf_file = sf.SoundFile(str(wav_path))
        except Exception:
            continue

        with sf_file:
            # Positive (1): 1.01s window ending lead_gap_sec BEFORE a real uh/um
            for t_start in pos_starts:
                w_end = t_start - lead_gap_sec
                w_start = w_end - window_sec
                if w_start < 0.0:
                    continue
                # Ensure no OTHER filler sits inside the pre-filler lookback window
                if _has_filler_in_range(filler_intervals, w_start, w_end):
                    continue
                pcm = _read_window_int16(sf_file, w_start, sample_rate, target_samples)
                if pcm is None:
                    continue
                mfcc = extract_features(
                    pcm,
                    sample_rate=sample_rate,
                    frame_size=frame_size,
                    hop_size=hop_size,
                    fft_size=audio_config["fft_size"],
                    num_mel_filters=audio_config["num_mel_filters"],
                    num_mfcc=num_mfcc,
                    alpha=audio_config["preemphasis_alpha"],
                )
                split_X[split_key].append(mfcc)
                split_y[split_key].append(1)

            # Negative (0): 1.01s window before a fluent Word with NO filler in [-2.0s, +2.5s]
            for t_start in neg_starts:
                w_end = t_start - lead_gap_sec
                w_start = w_end - window_sec
                if w_start < 0.0:
                    continue
                if _has_filler_in_range(filler_intervals, w_start - 1.0, t_start + 2.5):
                    continue
                pcm = _read_window_int16(sf_file, w_start, sample_rate, target_samples)
                if pcm is None:
                    continue
                mfcc = extract_features(
                    pcm,
                    sample_rate=sample_rate,
                    frame_size=frame_size,
                    hop_size=hop_size,
                    fft_size=audio_config["fft_size"],
                    num_mel_filters=audio_config["num_mel_filters"],
                    num_mfcc=num_mfcc,
                    alpha=audio_config["preemphasis_alpha"],
                )
                split_X[split_key].append(mfcc)
                split_y[split_key].append(0)

        processed_eps += 1
        if processed_eps % 25 == 0:
            print(f"Processed {processed_eps} episodes...", flush=True)

    arrays = {}
    summary = {}
    for split_key in ("train", "val", "test"):
        X_s = np.array(split_X[split_key], dtype=np.float32)[..., np.newaxis]
        y_s = np.array(split_y[split_key], dtype=np.int32)

        # Balance fluent (0) and pre_filler (1) per split cleanly
        idx0 = np.where(y_s == 0)[0]
        idx1 = np.where(y_s == 1)[0]
        cap = min(len(idx0), len(idx1))
        if split_key == "train" and max_train_per_class is not None:
            cap = min(cap, max_train_per_class)

        if cap > 0:
            pick0 = rng.choice(idx0, size=cap, replace=False)
            pick1 = rng.choice(idx1, size=cap, replace=False)
            chosen = np.concatenate([pick0, pick1])
            rng.shuffle(chosen)
            X_s = X_s[chosen]
            y_s = y_s[chosen]

        arrays[split_key] = (X_s, y_s)
        summary[split_key] = {
            "fluent": int(np.sum(y_s == 0)),
            "pre_filler": int(np.sum(y_s == 1)),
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

    print(f"Saved pre-filler dataset ({processed_eps} episodes) to: {output_path}")
    for split_key in ("train", "val", "test"):
        print(f"  {split_key:<5}: {summary[split_key]}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Extract real pre-filler vs fluent windows from PodcastFillers episodes")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--episode-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ML_DIR / "artifacts" / "prefiller_mfcc.npz")
    parser.add_argument("--lead-gap", type=float, default=0.10)
    parser.add_argument("--min-confidence", type=float, default=0.8)
    parser.add_argument("--max-train-per-class", type=int, default=8000)
    args = parser.parse_args()

    audio_config = load_config(ML_DIR / "configs" / "audio.json")
    model_config = load_config(ML_DIR / "configs" / "model.json")

    prepare_prefiller_dataset(
        csv_path=args.csv,
        episode_wav_dir=args.episode_dir,
        audio_config=audio_config,
        model_config=model_config,
        output_path=args.out,
        lead_gap_sec=args.lead_gap,
        min_confidence=args.min_confidence,
        max_train_per_class=args.max_train_per_class,
    )


if __name__ == "__main__":
    main()
