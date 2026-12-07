import numpy as np

from training.eval_adaptation import (
    fit_residual_sgd,
    l2_normalize,
    predict_residual_prefiller,
    predict_residual_sgd,
    step_incremental_residual_sgd,
    step_residual_prefiller,
)
from training.eval_step9 import compute_binary_metrics, compute_classification_metrics


def test_residual_sgd_reduces_loss_and_corrects_speaker_shift():
    rng = np.random.default_rng(123)
    num_classes = 4
    emb_dim = 64
    shots = 8

    # Construct 4 well-separated speaker voice clusters in 64-dim embedding space
    centers = l2_normalize(rng.normal(size=(num_classes, emb_dim)).astype(np.float32))
    embs = []
    labels = []
    for c in range(num_classes):
        cluster = centers[c] + 0.15 * rng.normal(size=(shots, emb_dim)).astype(np.float32)
        embs.append(l2_normalize(cluster))
        labels.append(np.full(shots, c, dtype=np.int32))

    X_emb = np.concatenate(embs, axis=0)
    y = np.concatenate(labels, axis=0)

    # Simulate a general model that struggles with this speaker's "uh" (class 2 -> confuses with speech 1)
    base_probs = np.full((len(y), num_classes), 0.05, dtype=np.float32)
    for i, lbl in enumerate(y):
        if lbl == 2:
            base_probs[i, 1] = 0.70
            base_probs[i, 2] = 0.20
        else:
            base_probs[i, lbl] = 0.85

    base_acc = float(np.mean(np.argmax(base_probs, axis=1) == y))
    assert base_acc < 0.80

    W, b, loss_before, loss_after = fit_residual_sgd(
        base_probs,
        X_emb,
        y,
        num_classes=num_classes,
        lr=0.35,
        epochs=80,
        l2=0.15,
    )

    assert W.shape == (num_classes, emb_dim)
    assert b.shape == (num_classes,)
    assert loss_after < loss_before

    adapted_probs = predict_residual_sgd(base_probs, X_emb, W, b)
    adapted_acc = float(np.mean(np.argmax(adapted_probs, axis=1) == y))
    assert adapted_acc > base_acc
    assert adapted_acc >= 0.95


def test_incremental_correction_preserves_prior_learning():
    rng = np.random.default_rng(7)
    emb_a = l2_normalize(rng.normal(size=(64,)).astype(np.float32))
    emb_b = l2_normalize(rng.normal(size=(64,)).astype(np.float32))
    # Make emb_b orthogonal to emb_a
    emb_b = l2_normalize(emb_b - float(np.dot(emb_b, emb_a)) * emb_a)

    base_a = np.array([0.05, 0.70, 0.20, 0.05], dtype=np.float32)
    base_b = np.array([0.05, 0.20, 0.05, 0.70], dtype=np.float32)

    W = np.zeros((4, 64), dtype=np.float32)
    b = np.zeros((4,), dtype=np.float32)

    W1, b1 = step_incremental_residual_sgd(W, b, base_a, emb_a, correct_label=2, lr=0.05, l2=0.0, steps=3)
    p_a1 = predict_residual_sgd(base_a[None, :], emb_a[None, :], W1, b1)[0]
    assert p_a1[2] > base_a[2]

    W2, b2 = step_incremental_residual_sgd(
        W1, b1, base_b, emb_b, correct_label=1, lr=0.05, l2=0.0, steps=3,
        replay_samples=[(base_a, emb_a, 2)],
    )
    p_b2 = predict_residual_sgd(base_b[None, :], emb_b[None, :], W2, b2)[0]
    p_a2 = predict_residual_sgd(base_a[None, :], emb_a[None, :], W2, b2)[0]
    assert p_b2[1] > base_b[1]
    assert p_a2[2] > base_a[2]


def test_personal_prefiller_improves_prequential_brier_on_shifted_speaker():
    rng = np.random.default_rng(42)
    w = np.zeros((64,), dtype=np.float32)
    bias = 0.0

    # Zero residuals reproduce base risk
    emb0 = l2_normalize(rng.normal(size=(64,)).astype(np.float32))
    assert abs(predict_residual_prefiller(emb0, 0.37, w, bias) - 0.37) < 1e-5

    # Simulate a speaker whose true pre-filler cue aligns with direction `signal`
    # even though the frozen base head predicts a flat 0.25 risk
    signal = l2_normalize(rng.normal(size=(64,)).astype(np.float32))
    base_briers = []
    pers_briers = []
    for step in range(120):
        filler_occurs = (step % 2 == 0)
        emb = l2_normalize((signal if filler_occurs else -signal) + 0.3 * rng.normal(size=(64,)).astype(np.float32))
        base_risk = 0.25
        w, bias, forecast = step_residual_prefiller(w, bias, emb, base_risk, filler_occurs, lr=0.08, l2=0.005)
        y = 1.0 if filler_occurs else 0.0
        if step >= 40:  # Evaluate after warmup
            base_briers.append((base_risk - y) ** 2)
            pers_briers.append((forecast - y) ** 2)

    assert float(np.mean(pers_briers)) < float(np.mean(base_briers))


def test_step9_metrics_helpers():
    y = np.array([1, 1, 0, 0], dtype=np.int32)
    p = np.array([0.9, 0.6, 0.4, 0.1], dtype=np.float32)
    m = compute_binary_metrics(y, p, threshold=0.5)
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["f1"] == 1.0
    assert abs(m["pr_auc"] - 1.0) < 1e-6
    assert m["brier"] < 0.10

    y_cls = np.array([0, 1, 2, 3], dtype=np.int32)
    probs = np.eye(4, dtype=np.float32)
    cm = compute_classification_metrics(y_cls, probs)
    assert cm["accuracy"] == 1.0
    assert cm["filler_f1"] == 1.0
    assert cm["fp_count"] == 0
