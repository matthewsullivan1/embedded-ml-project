"""Step 9 evaluation suite: Base vs Calibrated vs Continual classification and pre-filler forecasting.

Evaluates the exported INT8 TFLite multi-task model (`ml/artifacts/model.tflite`) using the
exact residual SGD and residual pre-filler update equations implemented in ESP32-S3 firmware:
  1. Held-out unseen speaker classification: Base -> Calibrated (8-shot) -> Continual (+ confirmed corrections).
  2. Held-out pre-filler forecasting: Fixed CNN head vs Constant Rate baseline vs 65-param
     PersonalPredictor vs Bias-Only fallback (strict prequential + frozen chronological split).
  3. Optional custom annotated WAV evaluation for live speaker recordings.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import tensorflow as tf

from preprocessing.features import extract_features
from training.dataset import load_audio, load_config, slice_or_pad
from training.eval_adaptation import (
    fit_residual_sgd,
    l2_normalize,
    predict_residual_prefiller,
    predict_residual_sgd,
    step_incremental_residual_sgd,
    step_residual_prefiller,
)
from training.prepare_podcastfillers import LABEL_MAP, generate_synthetic_silence

ML_DIR = Path(__file__).resolve().parent.parent


def run_tflite_multitask(
    interpreter: tf.lite.Interpreter,
    X: np.ndarray,
    num_classes: int = 4,
    embedding_dim: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the 3-output TFLite model and return (probs, embeddings, pre_filler_scores)."""
    inp_idx = interpreter.get_input_details()[0]["index"]
    prob_idx = None
    emb_idx = None
    pre_idx = None
    for d in interpreter.get_output_details():
        shape = tuple(d["shape"])
        if shape == (1, num_classes):
            prob_idx = d["index"]
        elif shape == (1, embedding_dim):
            emb_idx = d["index"]
        elif shape == (1, 1):
            pre_idx = d["index"]
    if prob_idx is None or emb_idx is None:
        raise ValueError("TFLite model must expose (1, 4) probs and (1, 64) embedding outputs")

    n = len(X)
    probs = np.empty((n, num_classes), dtype=np.float32)
    embs = np.empty((n, embedding_dim), dtype=np.float32)
    pre = np.zeros((n,), dtype=np.float32)
    for i in range(n):
        interpreter.set_tensor(inp_idx, X[i : i + 1].astype(np.float32))
        interpreter.invoke()
        probs[i] = interpreter.get_tensor(prob_idx)[0]
        embs[i] = interpreter.get_tensor(emb_idx)[0]
        if pre_idx is not None:
            pre[i] = float(interpreter.get_tensor(pre_idx).reshape(-1)[0])
    return probs, embs, pre


def compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute precision, recall, F1, PR-AUC (average precision), Brier, and BCE."""
    y = y_true.astype(np.float64)
    p = np.clip(probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
    pred = (p >= threshold).astype(np.int32)
    yt = y.astype(np.int32)

    tp = int(np.sum((pred == 1) & (yt == 1)))
    fp = int(np.sum((pred == 1) & (yt == 0)))
    fn = int(np.sum((pred == 0) & (yt == 1)))
    tn = int(np.sum((pred == 0) & (yt == 0)))

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    brier = float(np.mean((p - y) ** 2)) if len(y) > 0 else 0.0
    bce = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))) if len(y) > 0 else 0.0

    # Exact average precision (area under step precision-recall curve)
    total_pos = int(np.sum(yt == 1))
    pr_auc = 0.0
    if total_pos > 0:
        order = np.argsort(-p, kind="mergesort")
        y_sorted = yt[order]
        tp_cum = np.cumsum(y_sorted == 1)
        fp_cum = np.cumsum(y_sorted == 0)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1)
        recalls = tp_cum / total_pos
        prev_rec = 0.0
        for pr, rc, is_pos in zip(precisions, recalls, y_sorted):
            if is_pos == 1:
                pr_auc += float(pr) * float(rc - prev_rec)
                prev_rec = float(rc)

    return {
        "n": len(yt),
        "pos": total_pos,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "pr_auc": pr_auc,
        "brier": brier,
        "bce": bce,
    }


def compute_classification_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    """Compute 4-class accuracy plus filler (uh+um) precision, recall, F1, and FP/min."""
    preds = np.argmax(probs, axis=1)
    acc = float(np.mean(preds == y_true)) if len(y_true) > 0 else 0.0

    y_filler = np.isin(y_true, [2, 3]).astype(np.int32)
    p_filler = np.isin(preds, [2, 3]).astype(np.int32)

    tp = int(np.sum((p_filler == 1) & (y_filler == 1)))
    fp = int(np.sum((p_filler == 1) & (y_filler == 0)))
    fn = int(np.sum((p_filler == 0) & (y_filler == 1)))

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    # Each clip represents a ~1.0s window -> FP/min over evaluated non-filler + filler windows
    minutes = max(len(y_true) / 60.0, 1e-6)
    fp_per_min = fp / minutes

    per_class = {}
    for idx, name in enumerate(["silence", "speech", "uh", "um"]):
        yt_c = (y_true == idx)
        pr_c = (preds == idx)
        tp_c = int(np.sum(yt_c & pr_c))
        fp_c = int(np.sum((~yt_c) & pr_c))
        fn_c = int(np.sum(yt_c & (~pr_c)))
        p_c = tp_c / (tp_c + fp_c) if (tp_c + fp_c) > 0 else 0.0
        r_c = tp_c / (tp_c + fn_c) if (tp_c + fn_c) > 0 else 0.0
        f1_c = (2.0 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) > 0 else 0.0
        per_class[name] = {
            "support": int(np.sum(yt_c)),
            "precision": p_c,
            "recall": r_c,
            "f1": f1_c,
        }

    return {
        "n": int(len(y_true)),
        "accuracy": acc,
        "filler_precision": prec,
        "filler_recall": rec,
        "filler_f1": f1,
        "fp_count": fp,
        "fp_per_min": fp_per_min,
        "per_class": per_class,
    }


def evaluate_classification_stages(
    model_path: Path,
    csv_path: Path,
    clip_wav_dir: Path,
    audio_config: dict,
    model_config: dict,
    shots_per_class: int = 8,
    corr_pool_per_class: int = 4,
    min_eval_per_class: int = 5,
    max_corrections_per_show: int = 8,
    inc_lr: float = 0.01,
    inc_l2: float = 0.01,
    inc_steps: int = 3,
) -> dict:
    """Compare Base vs Calibrated vs Continual (+ confirmed corrections) on unseen test shows."""
    classes = model_config["classes"]
    class_to_idx = {name: i for i, name in enumerate(classes)}
    rng = np.random.default_rng(model_config["random_seed"])

    sample_rate = audio_config["sample_rate"]
    frame_size = audio_config["frame_size"]
    hop_size = audio_config["hop_size"]
    obs_frames = audio_config["observation_frames"]
    target_samples = (obs_frames - 1) * hop_size + frame_size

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

    all_y = []
    all_base = []
    all_cal = []
    all_cont = []
    total_corrections = 0
    evaluated_shows = 0

    min_needed = shots_per_class + corr_pool_per_class + min_eval_per_class

    for show_name, class_paths in sorted(by_show.items()):
        if any(len(class_paths[c]) < min_needed for c in (1, 2, 3)):
            continue

        cal_X, cal_y = [], []
        stream_X, stream_y = [], []
        eval_X, eval_y = [], []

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
                    cal_X.append(mfcc)
                    cal_y.append(c)
                elif idx < shots_per_class + corr_pool_per_class:
                    stream_X.append(mfcc)
                    stream_y.append(c)
                else:
                    eval_X.append(mfcc)
                    eval_y.append(c)

        # Synthetic silence clips split strictly across cal / stream / eval
        syn_total = shots_per_class + corr_pool_per_class + 8
        syn_sil = generate_synthetic_silence(syn_total, target_samples, audio_config, rng)
        for i in range(shots_per_class):
            cal_X.append(syn_sil[i])
            cal_y.append(0)
        for i in range(shots_per_class, shots_per_class + corr_pool_per_class):
            stream_X.append(syn_sil[i])
            stream_y.append(0)
        for i in range(shots_per_class + corr_pool_per_class, syn_total):
            eval_X.append(syn_sil[i])
            eval_y.append(0)

        cal_X_arr = np.array(cal_X, dtype=np.float32)
        cal_y_arr = np.array(cal_y, dtype=np.int32)
        stream_X_arr = np.array(stream_X, dtype=np.float32)
        stream_y_arr = np.array(stream_y, dtype=np.int32)
        eval_X_arr = np.array(eval_X, dtype=np.float32)
        eval_y_arr = np.array(eval_y, dtype=np.int32)

        # Stage 1: Initial 8-shot on-device calibration (exact firmware hyperparams)
        cal_probs, cal_embs, _ = run_tflite_multitask(interpreter, cal_X_arr)
        cal_embs = l2_normalize(cal_embs)
        W_cal, b_cal, _, _ = fit_residual_sgd(
            cal_probs,
            cal_embs,
            cal_y_arr,
            num_classes=len(classes),
            lr=0.35,
            epochs=80,
            l2=0.15,
        )

        # Seed bounded replay buffer (4 evenly-spaced samples per class) matching firmware
        replay_by_class: dict[int, list[tuple[np.ndarray, np.ndarray, int]]] = defaultdict(list)
        for c in range(len(classes)):
            idxs = np.where(cal_y_arr == c)[0][::2][:4]
            for i in idxs:
                replay_by_class[c].append((cal_probs[i], cal_embs[i], int(c)))

        # Stage 2: Continual corrections on independent stream (correct misclassifications)
        stream_probs, stream_embs, _ = run_tflite_multitask(interpreter, stream_X_arr)
        stream_embs = l2_normalize(stream_embs)
        order = rng.permutation(len(stream_y_arr))

        W_cont = W_cal.copy()
        b_cont = b_cal.copy()
        show_corrections = 0
        for idx in order:
            if show_corrections >= max_corrections_per_show:
                break
            pred_prob = predict_residual_sgd(
                stream_probs[idx : idx + 1],
                stream_embs[idx : idx + 1],
                W_cont,
                b_cont,
            )[0]
            pred_lbl = int(np.argmax(pred_prob))
            true_lbl = int(stream_y_arr[idx])
            if pred_lbl != true_lbl:
                flat_replay = [item for lst in replay_by_class.values() for item in lst]
                W_cont, b_cont = step_incremental_residual_sgd(
                    W_cont,
                    b_cont,
                    stream_probs[idx],
                    stream_embs[idx],
                    true_lbl,
                    lr=inc_lr,
                    l2=inc_l2,
                    steps=inc_steps,
                    replay_samples=flat_replay,
                )
                lst = replay_by_class[true_lbl]
                if len(lst) >= 4:
                    lst.pop(0)
                lst.append((stream_probs[idx], stream_embs[idx], true_lbl))
                show_corrections += 1

        total_corrections += show_corrections

        # Stage 3: Strictly held-out evaluation
        eval_base_probs, eval_embs, _ = run_tflite_multitask(interpreter, eval_X_arr)
        eval_embs = l2_normalize(eval_embs)
        eval_cal_probs = predict_residual_sgd(eval_base_probs, eval_embs, W_cal, b_cal)
        eval_cont_probs = predict_residual_sgd(eval_base_probs, eval_embs, W_cont, b_cont)

        all_y.append(eval_y_arr)
        all_base.append(eval_base_probs)
        all_cal.append(eval_cal_probs)
        all_cont.append(eval_cont_probs)
        evaluated_shows += 1

    if evaluated_shows == 0:
        return {"shows": 0}

    y_cat = np.concatenate(all_y)
    base_cat = np.concatenate(all_base)
    cal_cat = np.concatenate(all_cal)
    cont_cat = np.concatenate(all_cont)

    return {
        "shows": evaluated_shows,
        "total_eval_clips": int(len(y_cat)),
        "total_corrections": total_corrections,
        "base": compute_classification_metrics(y_cat, base_cat),
        "calibrated": compute_classification_metrics(y_cat, cal_cat),
        "continual": compute_classification_metrics(y_cat, cont_cat),
    }


def evaluate_prefiller_predictors(
    model_path: Path,
    prefiller_npz: Path,
    lr: float = 0.01,
    l2: float = 0.005,
    threshold: float = 0.50,
) -> dict:
    """Compare Fixed CNN pre-filler head, Constant Rate baseline, 65-param adapter, and Bias-Only."""
    data = np.load(prefiller_npz)
    X_test = data["X_test"].astype(np.float32)
    y_test = data["y_test"].astype(np.int32)

    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()

    _, embs, base_scores = run_tflite_multitask(interpreter, X_test)
    embs = l2_normalize(embs)

    n = len(y_test)
    # 1. Strict prequential evaluation across the held-out stream
    w_full = np.zeros((embs.shape[1],), dtype=np.float32)
    b_full = 0.0
    w_bias_only = np.zeros((embs.shape[1],), dtype=np.float32)
    b_bias_only = 0.0

    preq_full = np.empty((n,), dtype=np.float32)
    preq_bias = np.empty((n,), dtype=np.float32)
    preq_const = np.empty((n,), dtype=np.float32)

    seen_pos = 0
    for i in range(n):
        preq_const[i] = (seen_pos / i) if i > 0 else 0.5
        w_full, b_full, f_full = step_residual_prefiller(
            w_full, b_full, embs[i], float(base_scores[i]), bool(y_test[i] == 1), lr=lr, l2=l2
        )
        preq_full[i] = f_full

        # Bias-only update (w stays 0)
        p_bo = predict_residual_prefiller(embs[i], float(base_scores[i]), w_bias_only, b_bias_only)
        preq_bias[i] = p_bo
        err_bo = p_bo - (1.0 if y_test[i] == 1 else 0.0)
        b_bias_only = float(np.clip(b_bias_only - lr * err_bo, -5.0, 5.0))

        seen_pos += int(y_test[i] == 1)

    # 2. Frozen chronological 50/50 split (adapt on first half, freeze, score second half)
    split = n // 2
    w_split = np.zeros((embs.shape[1],), dtype=np.float32)
    b_split = 0.0
    b_split_bo = 0.0
    for i in range(split):
        w_split, b_split, _ = step_residual_prefiller(
            w_split, b_split, embs[i], float(base_scores[i]), bool(y_test[i] == 1), lr=lr, l2=l2
        )
        p_bo = predict_residual_prefiller(embs[i], float(base_scores[i]), w_bias_only, b_split_bo)
        b_split_bo = float(np.clip(b_split_bo - lr * (p_bo - float(y_test[i])), -5.0, 5.0))

    const_rate_first_half = float(np.mean(y_test[:split]))
    y_holdout = y_test[split:]
    base_holdout = base_scores[split:]
    const_holdout = np.full_like(base_holdout, const_rate_first_half)
    full_holdout = np.array(
        [
            predict_residual_prefiller(embs[i], float(base_scores[i]), w_split, b_split)
            for i in range(split, n)
        ],
        dtype=np.float32,
    )
    bo_holdout = np.array(
        [
            predict_residual_prefiller(embs[i], float(base_scores[i]), w_bias_only, b_split_bo)
            for i in range(split, n)
        ],
        dtype=np.float32,
    )

    return {
        "n_total": int(n),
        "n_pos": int(np.sum(y_test == 1)),
        "prequential": {
            "fixed_base": compute_binary_metrics(y_test, base_scores, threshold),
            "constant_rate": compute_binary_metrics(y_test, preq_const, threshold),
            "personal_65": compute_binary_metrics(y_test, preq_full, threshold),
            "bias_only": compute_binary_metrics(y_test, preq_bias, threshold),
        },
        "frozen_holdout_50_50": {
            "fixed_base": compute_binary_metrics(y_holdout, base_holdout, threshold),
            "constant_rate": compute_binary_metrics(y_holdout, const_holdout, threshold),
            "personal_65": compute_binary_metrics(y_holdout, full_holdout, threshold),
            "bias_only": compute_binary_metrics(y_holdout, bo_holdout, threshold),
        },
    }


def evaluate_annotated_wav(
    model_path: Path,
    wav_path: Path,
    annotations_path: Path,
    audio_config: dict,
    horizon_sec: float = 1.0,
    step_sec: float = 0.24,
) -> dict:
    """Evaluate a real speaker recording with manual filler onset/offset annotations (CSV or JSON).

    CSV columns: start_sec,end_sec,label (label in {uh, um}).
    JSON format: [{"start_sec": 4.2, "end_sec": 4.6, "label": "uh"}, ...]
    """
    if annotations_path.suffix.lower() == ".json":
        events = json.loads(annotations_path.read_text(encoding="utf-8"))
    else:
        events = []
        with open(annotations_path, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                events.append(
                    {
                        "start_sec": float(row["start_sec"]),
                        "end_sec": float(row["end_sec"]),
                        "label": row.get("label", "uh").strip().lower(),
                    }
                )

    sample_rate = audio_config["sample_rate"]
    frame_size = audio_config["frame_size"]
    hop_size = audio_config["hop_size"]
    obs_frames = audio_config["observation_frames"]
    target_samples = (obs_frames - 1) * hop_size + frame_size
    step_samples = max(1, int(round(step_sec * sample_rate)))

    samples = load_audio(wav_path, target_rate=sample_rate)
    windows = []
    window_ends = []
    for start in range(0, max(1, len(samples) - target_samples + 1), step_samples):
        clip = slice_or_pad(samples[start : start + target_samples], target_samples)[0]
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
        windows.append(mfcc)
        window_ends.append((start + target_samples) / sample_rate)

    X = np.array(windows, dtype=np.float32)
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    probs, embs, pre_scores = run_tflite_multitask(interpreter, X)
    embs = l2_normalize(embs)

    # Strictly causal pre-filler targets: exclude ongoing fillers, label 1 if new onset in (t_end, t_end + horizon]
    eligible_idx = []
    y_future = []
    for i, t_end in enumerate(window_ends):
        ongoing = any(ev["start_sec"] <= t_end <= ev["end_sec"] for ev in events)
        if ongoing or probs[i, 0] >= 0.45:
            continue
        future_onset = any(t_end < ev["start_sec"] <= t_end + horizon_sec for ev in events)
        eligible_idx.append(i)
        y_future.append(1 if future_onset else 0)

    y_arr = np.array(y_future, dtype=np.int32)
    base_elig = pre_scores[eligible_idx]
    embs_elig = embs[eligible_idx]

    w = np.zeros((embs.shape[1],), dtype=np.float32)
    b = 0.0
    preq_scores = np.empty((len(y_arr),), dtype=np.float32)
    for k in range(len(y_arr)):
        w, b, f = step_residual_prefiller(w, b, embs_elig[k], float(base_elig[k]), bool(y_arr[k] == 1))
        preq_scores[k] = f

    return {
        "wav": str(wav_path),
        "duration_sec": len(samples) / sample_rate,
        "annotated_fillers": len(events),
        "total_windows": len(window_ends),
        "eligible_windows": len(eligible_idx),
        "coverage": len(eligible_idx) / max(len(window_ends), 1),
        "fixed_base": compute_binary_metrics(y_arr, base_elig),
        "personal_65_prequential": compute_binary_metrics(y_arr, preq_scores),
    }


def print_summary(cls_res: dict | None, pre_res: dict | None) -> None:
    if cls_res and cls_res.get("shows", 0) > 0:
        print("\n=== Classification Benchmark (Held-Out Unseen Speakers) ===")
        print(
            f"Shows: {cls_res['shows']} | Held-out clips: {cls_res['total_eval_clips']} | "
            f"Confirmed corrections applied: {cls_res['total_corrections']}"
        )
        print(f"{'Metric':<28} | {'Base':>10} | {'Calibrated':>10} | {'Continual':>10}")
        print("-" * 68)
        for label, key, fmt in [
            ("4-class accuracy", "accuracy", "{:.2%}"),
            ("Filler precision", "filler_precision", "{:.2%}"),
            ("Filler recall", "filler_recall", "{:.2%}"),
            ("Filler F1", "filler_f1", "{:.2%}"),
            ("False pos / min", "fp_per_min", "{:.2f}"),
        ]:
            b_v = fmt.format(cls_res["base"][key])
            c_v = fmt.format(cls_res["calibrated"][key])
            k_v = fmt.format(cls_res["continual"][key])
            print(f"{label:<28} | {b_v:>10} | {c_v:>10} | {k_v:>10}")

    if pre_res:
        print("\n=== Pre-Filler Prediction Benchmark (Held-Out Test Set) ===")
        print(f"Windows: {pre_res['n_total']} (positives: {pre_res['n_pos']})")
        for mode_label, section in [
            ("Prequential (all windows)", pre_res["prequential"]),
            ("Frozen 50/50 holdout", pre_res["frozen_holdout_50_50"]),
        ]:
            print(f"\n[{mode_label}]")
            print(
                f"{'Model':<18} | {'Prec':>7} | {'Rec':>7} | {'F1':>7} | {'PR-AUC':>7} | {'Brier':>7} | {'BCE':>7}"
            )
            print("-" * 76)
            for name in ["fixed_base", "constant_rate", "personal_65", "bias_only"]:
                m = section[name]
                print(
                    f"{name:<18} | {m['precision']:7.3f} | {m['recall']:7.3f} | "
                    f"{m['f1']:7.3f} | {m['pr_auc']:7.3f} | {m['brier']:7.4f} | {m['bce']:7.4f}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 9 self-learning evaluation suite")
    parser.add_argument("--model", type=Path, default=ML_DIR / "artifacts" / "model.tflite")
    parser.add_argument(
        "--csv",
        type=Path,
        default=ML_DIR / "datasets" / "raw" / "podcastfillers" / "PodcastFillers.csv",
    )
    parser.add_argument(
        "--clip-dir",
        type=Path,
        default=ML_DIR / "datasets" / "raw" / "podcastfillers" / "PodcastFillers" / "audio" / "clip_wav",
    )
    parser.add_argument(
        "--prefiller-npz",
        type=Path,
        default=ML_DIR / "artifacts" / "prefiller_mfcc.npz",
    )
    parser.add_argument("--wav", type=Path, default=None, help="Optional annotated speaker WAV")
    parser.add_argument("--annotations", type=Path, default=None, help="CSV/JSON filler annotations for --wav")
    parser.add_argument("--inc-lr", type=float, default=0.01)
    parser.add_argument("--pred-lr", type=float, default=0.01)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    audio_config = load_config(ML_DIR / "configs" / "audio.json")
    model_config = load_config(ML_DIR / "configs" / "model.json")

    results: dict = {}
    if args.wav is not None and args.annotations is not None:
        results["annotated_wav"] = evaluate_annotated_wav(
            args.model, args.wav, args.annotations, audio_config
        )
        print(json.dumps(results["annotated_wav"], indent=2))
    else:
        cls_res = None
        if args.csv.exists() and args.clip_dir.exists():
            cls_res = evaluate_classification_stages(
                args.model,
                args.csv,
                args.clip_dir,
                audio_config,
                model_config,
                inc_lr=args.inc_lr,
            )
            results["classification"] = cls_res

        pre_res = None
        if args.prefiller_npz.exists():
            pre_res = evaluate_prefiller_predictors(
                args.model,
                args.prefiller_npz,
                lr=args.pred_lr,
            )
            results["prefiller"] = pre_res

        print_summary(cls_res, pre_res)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
