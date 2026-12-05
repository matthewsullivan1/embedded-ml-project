import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import tensorflow as tf

from preprocessing.features import extract_features
from training.dataset import load_audio, load_config, slice_or_pad
from training.prepare_podcastfillers import LABEL_MAP, generate_synthetic_silence

ML_DIR = Path(__file__).resolve().parent.parent


def l2_normalize(vecs: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    return vecs / np.maximum(norms, eps)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def run_tflite_batch(
    interpreter: tf.lite.Interpreter,
    X: np.ndarray,
    num_classes: int = 4,
    embedding_dim: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the dual-output TFLite model and return (probs, embeddings)."""
    inp_idx = interpreter.get_input_details()[0]["index"]
    prob_idx = None
    emb_idx = None
    for d in interpreter.get_output_details():
        shape = tuple(d["shape"])
        if shape == (1, num_classes):
            prob_idx = d["index"]
        elif shape == (1, embedding_dim):
            emb_idx = d["index"]
    if prob_idx is None or emb_idx is None:
        raise ValueError("TFLite model must expose both (1, 4) probs and (1, 64) embedding outputs")

    probs = np.empty((len(X), num_classes), dtype=np.float32)
    embs = np.empty((len(X), embedding_dim), dtype=np.float32)
    for i in range(len(X)):
        interpreter.set_tensor(inp_idx, X[i : i + 1].astype(np.float32))
        interpreter.invoke()
        probs[i] = interpreter.get_tensor(prob_idx)[0]
        embs[i] = interpreter.get_tensor(emb_idx)[0]
    return probs, embs


def evaluate_few_shot_adaptation(
    model_path: Path,
    csv_path: Path,
    clip_wav_dir: Path,
    audio_config: dict,
    model_config: dict,
    shots_per_class: int = 5,
    alpha: float = 0.35,
    temperature: float = 8.0,
) -> dict:
    """Benchmark 0-shot general model vs K-shot prototype adaptation per unseen test podcast."""
    classes = model_config["classes"]
    class_to_idx = {name: i for i, name in enumerate(classes)}
    rng = np.random.default_rng(model_config["random_seed"])

    sample_rate = audio_config["sample_rate"]
    frame_size = audio_config["frame_size"]
    hop_size = audio_config["hop_size"]
    obs_frames = audio_config["observation_frames"]
    target_samples = (obs_frames - 1) * hop_size + frame_size

    # Group unseen test clips by podcast_filename (each show has its own hosts/accents/mics)
    by_show: dict[str, dict[int, list[Path]]] = defaultdict(lambda: defaultdict(list))
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("episode_split_subset") != "test":
                continue
            if float(row.get("confidence", 0.0)) < 0.8:
                continue
            raw_label = row.get("label_full_vocab") or row.get("fullvoc_label", "")
            target_class = LABEL_MAP.get(raw_label)
            if target_class not in class_to_idx:
                continue
            wav_path = clip_wav_dir / row.get("clip_split_subset", "") / row.get("clip_name", "")
            if wav_path.exists():
                by_show[row["podcast_filename"]][class_to_idx[target_class]].append(wav_path)

    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()

    base_correct = 0
    adapt_correct = 0
    total_eval = 0
    evaluated_shows = 0

    for show_name, class_paths in sorted(by_show.items()):
        # Require at least (shots + 5) clips each for speech, uh, um to run a fair test
        if any(len(class_paths[c]) < shots_per_class + 5 for c in (1, 2, 3)):
            continue

        support_X, support_y = [], []
        query_X, query_y = [], []

        for c in (1, 2, 3):
            paths = list(class_paths[c])
            rng.shuffle(paths)
            for idx, p in enumerate(paths):
                samples = load_audio(p, target_rate=sample_rate)
                clip = slice_or_pad(samples, target_samples)[0]
                mfcc = extract_features(
                    clip,
                    sample_rate=sample_rate,
                    frame_size=frame_size,
                    hop_size=hop_size,
                    fft_size=audio_config["fft_size"],
                    num_mel_filters=audio_config["num_mel_filters"],
                    num_mfcc=audio_config["num_mfcc"],
                    alpha=audio_config["preemphasis_alpha"],
                )[..., np.newaxis]
                if idx < shots_per_class:
                    support_X.append(mfcc)
                    support_y.append(c)
                else:
                    query_X.append(mfcc)
                    query_y.append(c)

        # Add silence calibration & query clips (real Noise if present + quiet room)
        syn_sil = generate_synthetic_silence(shots_per_class + 10, target_samples, audio_config, rng)
        for i in range(shots_per_class):
            support_X.append(syn_sil[i])
            support_y.append(0)
        for i in range(shots_per_class, len(syn_sil)):
            query_X.append(syn_sil[i])
            query_y.append(0)

        support_X_arr = np.array(support_X, dtype=np.float32)
        support_y_arr = np.array(support_y, dtype=np.int32)
        query_X_arr = np.array(query_X, dtype=np.float32)
        query_y_arr = np.array(query_y, dtype=np.int32)

        _, sup_embs = run_tflite_batch(interpreter, support_X_arr)
        sup_embs = l2_normalize(sup_embs)

        prototypes = np.zeros((len(classes), sup_embs.shape[1]), dtype=np.float32)
        for c in range(len(classes)):
            proto = np.mean(sup_embs[support_y_arr == c], axis=0)
            prototypes[c] = proto / max(float(np.linalg.norm(proto)), 1e-8)

        q_base_probs, q_embs = run_tflite_batch(interpreter, query_X_arr)
        q_embs = l2_normalize(q_embs)
        q_proto_probs = softmax((q_embs @ prototypes.T) * temperature)
        q_blended = (1.0 - alpha) * q_base_probs + alpha * q_proto_probs

        b_acc = float(np.mean(np.argmax(q_base_probs, axis=1) == query_y_arr))
        a_acc = float(np.mean(np.argmax(q_blended, axis=1) == query_y_arr))
        base_correct += int(np.sum(np.argmax(q_base_probs, axis=1) == query_y_arr))
        adapt_correct += int(np.sum(np.argmax(q_blended, axis=1) == query_y_arr))
        total_eval += len(query_y_arr)
        evaluated_shows += 1

        print(
            f"  {show_name[:38]:<38} | n={len(query_y_arr):>3} | "
            f"base: {b_acc:6.2%} -> adapted: {a_acc:6.2%} ({a_acc - b_acc:+.2%})"
        )

    base_overall = base_correct / max(total_eval, 1)
    adapt_overall = adapt_correct / max(total_eval, 1)
    print(f"\nEvaluated {evaluated_shows} unseen podcast shows ({total_eval} query clips, {shots_per_class}-shot):")
    print(f"  General DS-CNN (0-shot):           {base_overall:.2%}")
    print(f"  + Personal Prototypes ({shots_per_class}-shot):  {adapt_overall:.2%} ({adapt_overall - base_overall:+.2%})")
    return {
        "shows": evaluated_shows,
        "total_eval": total_eval,
        "base_acc": base_overall,
        "adapted_acc": adapt_overall,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark K-shot personal voice adaptation on unseen test shows")
    parser.add_argument("--model", type=Path, default=ML_DIR / "artifacts" / "model.tflite")
    parser.add_argument("--csv", type=Path, default=ML_DIR / "datasets" / "raw" / "podcastfillers" / "PodcastFillers.csv")
    parser.add_argument("--clip-dir", type=Path, default=ML_DIR / "datasets" / "raw" / "podcastfillers" / "PodcastFillers" / "audio" / "clip_wav")
    parser.add_argument("--shots", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.35)
    parser.add_argument("--temperature", type=float, default=8.0)
    args = parser.parse_args()

    audio_config = load_config(ML_DIR / "configs" / "audio.json")
    model_config = load_config(ML_DIR / "configs" / "model.json")

    evaluate_few_shot_adaptation(
        model_path=args.model,
        csv_path=args.csv,
        clip_wav_dir=args.clip_dir,
        audio_config=audio_config,
        model_config=model_config,
        shots_per_class=args.shots,
        alpha=args.alpha,
        temperature=args.temperature,
    )


if __name__ == "__main__":
    main()
