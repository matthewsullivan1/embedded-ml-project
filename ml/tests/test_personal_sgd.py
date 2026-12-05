import numpy as np

from training.eval_adaptation import fit_residual_sgd, l2_normalize, predict_residual_sgd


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
