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


def fit_residual_sgd(
    base_probs: np.ndarray,
    embeddings: np.ndarray,
    labels: np.ndarray,
    num_classes: int = 4,
    lr: float = 0.8,
    epochs: int = 80,
    l2: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Train a residual linear head (W, b) via L2-regularized cross-entropy SGD.

    Computes logits = log(base_probs + eps) + embeddings @ W.T + b.
    Starts at W=0, b=0 (exact base model) and uses gradient descent to correct
    speaker-specific accent/mic errors without forgetting general knowledge.
    """
    n, dim = embeddings.shape
    W = np.zeros((num_classes, dim), dtype=np.float32)
    b = np.zeros((num_classes,), dtype=np.float32)
    base_logits = np.log(np.clip(base_probs, 1e-6, 1.0)).astype(np.float32)

    one_hot = np.zeros((n, num_classes), dtype=np.float32)
    one_hot[np.arange(n), labels] = 1.0

    initial_loss = 0.0
    final_loss = 0.0
    for ep in range(epochs):
        logits = base_logits + embeddings @ W.T + b[None, :]
        probs = softmax(logits)
        ce = -float(np.mean(np.log(np.clip(probs[np.arange(n), labels], 1e-7, 1.0))))
        reg = 0.5 * l2 * (float(np.sum(W * W)) + float(np.sum(b * b)))
        loss = ce + reg
        if ep == 0:
            initial_loss = loss
        final_loss = loss

        diff = (probs - one_hot) / float(n)  # (n, C)
        grad_W = diff.T @ embeddings + l2 * W
        grad_b = np.sum(diff, axis=0) + l2 * b

        W -= lr * grad_W
        b -= lr * grad_b

    return W, b, initial_loss, final_loss


def predict_residual_sgd(
    base_probs: np.ndarray,
    embeddings: np.ndarray,
    W: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """Apply trained residual SGD weights on top of base DS-CNN probabilities."""
    base_logits = np.log(np.clip(base_probs, 1e-6, 1.0)).astype(np.float32)
    return softmax(base_logits + embeddings @ W.T + b[None, :])


def step_incremental_residual_sgd(
    W: np.ndarray,
    b: np.ndarray,
    base_prob: np.ndarray,
    embedding: np.ndarray,
    correct_label: int,
    lr: float = 0.01,
    l2: float = 0.01,
    steps: int = 3,
    replay_samples: list[tuple[np.ndarray, np.ndarray, int]] | None = None,
    replay_weight: float = 0.25,
    max_weight_abs: float = 5.0,
    max_grad_norm: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference Python mirror of firmware PersonalAdapter::learnFromCorrection."""
    W_new = W.astype(np.float32).copy()
    b_new = b.astype(np.float32).copy()
    num_classes = W_new.shape[0]
    norm_emb = l2_normalize(embedding.astype(np.float32))
    base_logits = np.log(np.clip(base_prob.astype(np.float32), 1e-6, 1.0))

    samples: list[tuple[np.ndarray, np.ndarray, int, float]] = [
        (base_logits, norm_emb, int(correct_label), 1.0)
    ]
    if replay_samples:
        for r_probs, r_emb, r_lbl in replay_samples:
            samples.append(
                (
                    np.log(np.clip(r_probs.astype(np.float32), 1e-6, 1.0)),
                    l2_normalize(r_emb.astype(np.float32)),
                    int(r_lbl),
                    float(replay_weight),
                )
            )

    total_weight = sum(s[3] for s in samples)
    for _ in range(steps):
        grad_W = np.zeros_like(W_new)
        grad_b = np.zeros_like(b_new)
        for s_logits, s_emb, s_lbl, s_w in samples:
            probs = softmax(s_logits + W_new @ s_emb + b_new)
            one_hot = np.zeros(num_classes, dtype=np.float32)
            one_hot[s_lbl] = 1.0
            err = (probs - one_hot) * s_w
            grad_b += err
            grad_W += np.outer(err, s_emb)

        grad_W = grad_W / total_weight + l2 * W_new
        grad_b = grad_b / total_weight + l2 * b_new
        grad_norm = float(np.sqrt(np.sum(grad_W * grad_W) + np.sum(grad_b * grad_b)))
        scale = min(1.0, max_grad_norm / grad_norm) if grad_norm > max_grad_norm else 1.0

        W_new = np.clip(W_new - lr * scale * grad_W, -max_weight_abs, max_weight_abs)
        b_new = np.clip(b_new - lr * scale * grad_b, -max_weight_abs, max_weight_abs)

    return W_new, b_new


def _stable_sigmoid(z: float) -> float:
    if z >= 0.0:
        return float(1.0 / (1.0 + np.exp(-z)))
    ez = float(np.exp(z))
    return float(ez / (1.0 + ez))


def predict_residual_prefiller(
    embedding: np.ndarray,
    base_risk: float,
    w: np.ndarray,
    bias: float,
    eps: float = 1e-6,
) -> float:
    """Reference Python mirror of firmware PersonalPredictor::predict."""
    p0 = float(np.clip(base_risk, eps, 1.0 - eps))
    base_logit = float(np.log(p0 / (1.0 - p0)))
    norm_emb = l2_normalize(embedding.astype(np.float32))
    z = base_logit + float(np.dot(w.astype(np.float32), norm_emb)) + float(bias)
    return _stable_sigmoid(z)


def step_residual_prefiller(
    w: np.ndarray,
    bias: float,
    embedding: np.ndarray,
    base_risk: float,
    filler_occurred: bool,
    lr: float = 0.01,
    l2: float = 0.005,
    max_weight_abs: float = 5.0,
) -> tuple[np.ndarray, float, float]:
    """Reference Python mirror of firmware PersonalPredictor::learn.

    Returns (new_w, new_bias, prequential_forecast_before_update).
    """
    norm_emb = l2_normalize(embedding.astype(np.float32))
    p = predict_residual_prefiller(norm_emb, base_risk, w, bias)
    y = 1.0 if filler_occurred else 0.0
    err = p - y
    w_new = np.clip(
        w.astype(np.float32) - lr * (err * norm_emb + l2 * w.astype(np.float32)),
        -max_weight_abs,
        max_weight_abs,
    )
    bias_new = float(np.clip(bias - lr * err, -max_weight_abs, max_weight_abs))
    return w_new, bias_new, p


def evaluate_few_shot_adaptation(
    model_path: Path,
    csv_path: Path,
    clip_wav_dir: Path,
    audio_config: dict,
    model_config: dict,
    shots_per_class: int = 5,
    alpha: float = 0.35,
    temperature: float = 8.0,
    sgd_lr: float = 0.35,
    sgd_epochs: int = 80,
    sgd_l2: float = 0.15,
) -> dict:
    """Benchmark 0-shot general model vs K-shot prototypes vs K-shot on-device SGD backprop."""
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
    proto_correct = 0
    sgd_correct = 0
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

        # Add silence calibration & query clips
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

        sup_base_probs, sup_embs = run_tflite_batch(interpreter, support_X_arr)
        sup_embs = l2_normalize(sup_embs)

        # Method A: Prototype averaging (previous baseline)
        prototypes = np.zeros((len(classes), sup_embs.shape[1]), dtype=np.float32)
        for c in range(len(classes)):
            proto = np.mean(sup_embs[support_y_arr == c], axis=0)
            prototypes[c] = proto / max(float(np.linalg.norm(proto)), 1e-8)

        # Method B: Real on-device residual SGD backpropagation (260 trainable floats)
        W_sgd, b_sgd, _, _ = fit_residual_sgd(
            sup_base_probs,
            sup_embs,
            support_y_arr,
            num_classes=len(classes),
            lr=sgd_lr,
            epochs=sgd_epochs,
            l2=sgd_l2,
        )

        q_base_probs, q_embs = run_tflite_batch(interpreter, query_X_arr)
        q_embs = l2_normalize(q_embs)
        q_proto_probs = softmax((q_embs @ prototypes.T) * temperature)
        q_proto_blended = (1.0 - alpha) * q_base_probs + alpha * q_proto_probs
        q_sgd_probs = predict_residual_sgd(q_base_probs, q_embs, W_sgd, b_sgd)

        b_acc = float(np.mean(np.argmax(q_base_probs, axis=1) == query_y_arr))
        p_acc = float(np.mean(np.argmax(q_proto_blended, axis=1) == query_y_arr))
        s_acc = float(np.mean(np.argmax(q_sgd_probs, axis=1) == query_y_arr))

        base_correct += int(np.sum(np.argmax(q_base_probs, axis=1) == query_y_arr))
        proto_correct += int(np.sum(np.argmax(q_proto_blended, axis=1) == query_y_arr))
        sgd_correct += int(np.sum(np.argmax(q_sgd_probs, axis=1) == query_y_arr))
        total_eval += len(query_y_arr)
        evaluated_shows += 1

        print(
            f"  {show_name[:34]:<34} | n={len(query_y_arr):>3} | "
            f"0-shot: {b_acc:6.2%} | proto: {p_acc:6.2%} | SGD: {s_acc:6.2%} ({s_acc - b_acc:+.2%})"
        )

    base_overall = base_correct / max(total_eval, 1)
    proto_overall = proto_correct / max(total_eval, 1)
    sgd_overall = sgd_correct / max(total_eval, 1)
    print(f"\nEvaluated {evaluated_shows} unseen podcast shows ({total_eval} query clips, {shots_per_class}-shot):")
    print(f"  General DS-CNN (0-shot):                 {base_overall:.2%}")
    print(f"  + Prototype Averaging ({shots_per_class}-shot):        {proto_overall:.2%} ({proto_overall - base_overall:+.2%})")
    print(f"  + On-Device SGD Backprop ({shots_per_class}-shot):     {sgd_overall:.2%} ({sgd_overall - base_overall:+.2%})")
    return {
        "shows": evaluated_shows,
        "total_eval": total_eval,
        "base_acc": base_overall,
        "proto_acc": proto_overall,
        "sgd_acc": sgd_overall,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark K-shot personal voice adaptation on unseen test shows")
    parser.add_argument("--model", type=Path, default=ML_DIR / "artifacts" / "model.tflite")
    parser.add_argument("--csv", type=Path, default=ML_DIR / "datasets" / "raw" / "podcastfillers" / "PodcastFillers.csv")
    parser.add_argument("--clip-dir", type=Path, default=ML_DIR / "datasets" / "raw" / "podcastfillers" / "PodcastFillers" / "audio" / "clip_wav")
    parser.add_argument("--shots", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=0.35)
    parser.add_argument("--temperature", type=float, default=8.0)
    parser.add_argument("--sgd-lr", type=float, default=0.35)
    parser.add_argument("--sgd-epochs", type=int, default=80)
    parser.add_argument("--sgd-l2", type=float, default=0.15)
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
        sgd_lr=args.sgd_lr,
        sgd_epochs=args.sgd_epochs,
        sgd_l2=args.sgd_l2,
    )


if __name__ == "__main__":
    main()
