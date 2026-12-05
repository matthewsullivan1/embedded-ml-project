import argparse
import sys
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import tensorflow as tf

ML_DIR = Path(__file__).resolve().parent.parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from preprocessing.features import extract_features
from training.dataset import load_audio, load_config, slice_or_pad


def load_interpreter(model_path: Path) -> tf.lite.Interpreter:
    if not model_path.exists():
        raise FileNotFoundError(
            f"TFLite model not found: {model_path}. Run `python -m training.export` first."
        )
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    return interpreter


def predict_clip(
    interpreter: tf.lite.Interpreter,
    clip_int16: np.ndarray,
    audio_config: dict,
) -> np.ndarray:
    """Turn one 1.01s int16 audio clip into MFCCs and run TFLite inference."""
    mfcc = extract_features(
        clip_int16,
        sample_rate=audio_config["sample_rate"],
        frame_size=audio_config["frame_size"],
        hop_size=audio_config["hop_size"],
        fft_size=audio_config["fft_size"],
        num_mel_filters=audio_config["num_mel_filters"],
        num_mfcc=audio_config["num_mfcc"],
        alpha=audio_config["preemphasis_alpha"],
    )
    input_tensor = mfcc[np.newaxis, ..., np.newaxis].astype(np.float32)

    input_idx = interpreter.get_input_details()[0]["index"]
    interpreter.set_tensor(input_idx, input_tensor)
    interpreter.invoke()

    # Support both single-output (4 probs) and dual-output (4 probs + 64-dim embedding) models
    for detail in interpreter.get_output_details():
        tensor = interpreter.get_tensor(detail["index"])
        if tensor.ndim == 2 and tensor.shape[1] == 4:
            return tensor[0]

    return interpreter.get_tensor(interpreter.get_output_details()[0]["index"])[0]


def format_prediction_line(
    time_label: str,
    probs: np.ndarray,
    classes: list[str],
    threshold: float,
    silence_streak_sec: float,
) -> str:
    best_idx = int(np.argmax(probs))
    label = classes[best_idx]
    conf = float(probs[best_idx])

    filled = int(round(conf * 20))
    bar = "#" * filled + " " * (20 - filled)
    detail = " ".join(f"{name[:3]}:{probs[i] * 100:4.0f}%" for i, name in enumerate(classes))

    tag = ""
    if label in {"uh", "um"} and conf >= threshold:
        tag = f"  <-- FILLER ({label.upper()})"
    elif label == "silence" and silence_streak_sec >= 2.0:
        tag = f"  <-- LONG PAUSE ({silence_streak_sec:.1f}s)"

    return f"{time_label} | {label:<7} {conf * 100:5.1f}% | {bar} | {detail}{tag}"


def predict_wav_file(
    wav_path: Path,
    model_path: Path,
    audio_config: dict,
    model_config: dict,
    step_sec: float = 0.25,
    threshold: float = 0.6,
) -> list[dict]:
    """Slide a 1.01s window across a .wav recording and print guesses."""
    interpreter = load_interpreter(model_path)
    classes = model_config["classes"]

    sample_rate = audio_config["sample_rate"]
    frame_size = audio_config["frame_size"]
    hop_size = audio_config["hop_size"]
    obs_frames = audio_config["observation_frames"]
    target_samples = (obs_frames - 1) * hop_size + frame_size
    step_samples = max(1, int(round(step_sec * sample_rate)))

    samples = load_audio(wav_path, target_rate=sample_rate)
    duration = len(samples) / sample_rate
    print(f"Scanning {wav_path} ({duration:.2f}s) with {model_path.name}...\n")

    if len(samples) < target_samples:
        windows = [(0, slice_or_pad(samples, target_samples)[0])]
    else:
        windows = [
            (start, samples[start : start + target_samples])
            for start in range(0, len(samples) - target_samples + 1, step_samples)
        ]

    results = []
    silence_streak_sec = 0.0
    max_pause_sec = 0.0
    filler_hits = {"uh": 0, "um": 0}

    for start, clip in windows:
        probs = predict_clip(interpreter, clip, audio_config)
        best_idx = int(np.argmax(probs))
        label = classes[best_idx]
        conf = float(probs[best_idx])

        if label == "silence" and conf >= threshold:
            silence_streak_sec = (1.01 if silence_streak_sec == 0.0 else silence_streak_sec + step_sec)
            max_pause_sec = max(max_pause_sec, silence_streak_sec)
        else:
            silence_streak_sec = 0.0

        if label in filler_hits and conf >= threshold:
            filler_hits[label] += 1

        start_s = start / sample_rate
        end_s = (start + target_samples) / sample_rate
        time_label = f"{start_s:5.2f}s - {end_s:5.2f}s"
        print(format_prediction_line(time_label, probs, classes, threshold, silence_streak_sec))

        results.append({
            "start": start_s,
            "end": end_s,
            "label": label,
            "confidence": conf,
            "probs": probs.tolist(),
        })

    print("\nSummary:")
    print(f"  Windows scanned: {len(results)}")
    print(f"  Confident 'uh' windows (>={threshold:.0%}): {filler_hits['uh']}")
    print(f"  Confident 'um' windows (>={threshold:.0%}): {filler_hits['um']}")
    print(f"  Longest quiet pause: {max_pause_sec:.2f}s")
    return results


def predict_live_mic(
    model_path: Path,
    audio_config: dict,
    model_config: dict,
    step_sec: float = 0.25,
    threshold: float = 0.6,
) -> None:
    """Listen continuously from the Mac microphone and print live guesses."""
    interpreter = load_interpreter(model_path)
    classes = model_config["classes"]

    sample_rate = audio_config["sample_rate"]
    frame_size = audio_config["frame_size"]
    hop_size = audio_config["hop_size"]
    obs_frames = audio_config["observation_frames"]
    target_samples = (obs_frames - 1) * hop_size + frame_size
    step_samples = max(1, int(round(step_sec * sample_rate)))

    ring_buffer = np.zeros(target_samples, dtype=np.int16)
    filled_samples = 0
    silence_streak_sec = 0.0
    started_at = time.monotonic()

    print(f"Listening live with {model_path.name} (updating every {step_sec:.2f}s).")
    print("Speak normally, pause, or say 'uh' / 'um'. Press Ctrl+C to stop.\n")

    try:
        with sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
            blocksize=step_samples,
        ) as stream:
            while True:
                chunk, overflowed = stream.read(step_samples)
                mono = chunk[:, 0]
                n = len(mono)

                # Slide rolling buffer left and append the newest audio chunk
                ring_buffer = np.roll(ring_buffer, -n)
                ring_buffer[-n:] = mono
                filled_samples = min(target_samples, filled_samples + n)

                if filled_samples < target_samples:
                    continue

                probs = predict_clip(interpreter, ring_buffer, audio_config)
                best_idx = int(np.argmax(probs))
                label = classes[best_idx]
                conf = float(probs[best_idx])

                if label == "silence" and conf >= threshold:
                    silence_streak_sec = (
                        1.01 if silence_streak_sec == 0.0 else silence_streak_sec + step_sec
                    )
                else:
                    silence_streak_sec = 0.0

                elapsed = time.monotonic() - started_at
                time_label = f"{elapsed:6.2f}s"
                note = " [audio drop]" if overflowed else ""
                print(
                    format_prediction_line(time_label, probs, classes, threshold, silence_streak_sec)
                    + note,
                    flush=True,
                )
    except KeyboardInterrupt:
        print("\nStopped live listening.")


def main():
    parser = argparse.ArgumentParser(
        description="Slide the exported TFLite model over a .wav file or live microphone"
    )
    parser.add_argument(
        "audio",
        type=Path,
        nargs="?",
        default=None,
        help="Path to a .wav file to scan (omit if using --live)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Listen live from your Mac microphone",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=ML_DIR / "artifacts" / "model.tflite",
        help="Path to exported .tflite model",
    )
    parser.add_argument(
        "--step",
        type=float,
        default=0.25,
        help="Seconds to slide the 1.01s window each step (default: 0.25)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.6,
        help="Minimum confidence to flag a filler or pause (default: 0.6)",
    )
    args = parser.parse_args()

    if not args.live and args.audio is None:
        parser.error("Provide a .wav file path OR pass --live to use your microphone.")

    audio_config = load_config(ML_DIR / "configs" / "audio.json")
    model_config = load_config(ML_DIR / "configs" / "model.json")

    if args.live:
        predict_live_mic(args.model, audio_config, model_config, args.step, args.threshold)
    else:
        predict_wav_file(args.audio, args.model, audio_config, model_config, args.step, args.threshold)


if __name__ == "__main__":
    main()
