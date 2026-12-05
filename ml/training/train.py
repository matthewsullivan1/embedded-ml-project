import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras

from training.dataset import load_config, load_dataset, split_dataset
from training.model import build_model, build_multitask_model

ML_DIR = Path(__file__).resolve().parent.parent


def make_dummy_data(
    audio_config: dict,
    model_config: dict,
    samples_per_class: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Create fake MFCC grids so we can test training before real audio arrives."""
    rng = np.random.default_rng(model_config["random_seed"])
    obs_frames = audio_config["observation_frames"]
    num_mfcc = audio_config["num_mfcc"]
    num_classes = len(model_config["classes"])

    X_list = []
    y_list = []
    for label in range(num_classes):
        # Give each fake class a different average value so the model can learn it
        fake_grids = rng.normal(
            loc=float(label) * 2.0,
            scale=1.0,
            size=(samples_per_class, obs_frames, num_mfcc, 1),
        ).astype(np.float32)
        X_list.append(fake_grids)
        y_list.append(np.full(samples_per_class, label, dtype=np.int32))

    return np.concatenate(X_list, axis=0), np.concatenate(y_list, axis=0)


def _augment_mfcc_tensor(x: tf.Tensor) -> tf.Tensor:
    """Apply PDM mic-simulation (gain + EQ tilt), time shift, SpecAugment, and noise."""
    # 1. PDM mic gain / shirt-clip distance simulation (constant C0 offset per clip)
    #    and tiny MEMS frequency-response EQ shift (constant C1..C12 cepstral bias per clip).
    c0_shift = tf.random.uniform([1, 1, 1], -14.0, 14.0, dtype=tf.float32)
    eq_shift = tf.random.normal([1, 12, 1], mean=0.0, stddev=1.2, dtype=tf.float32)
    mic_bias = tf.concat([c0_shift, eq_shift], axis=1)
    x = x + mic_bias

    # 2. Small temporal shift (up to +/- 80 ms)
    shift = tf.random.uniform([], -4, 5, dtype=tf.int32)
    x = tf.roll(x, shift=shift, axis=0)

    # 3. SpecAugment time mask
    num_frames = tf.shape(x)[0]
    do_time_mask = tf.random.uniform([]) < 0.5

    def apply_time_mask():
        width = tf.random.uniform([], 1, 7, dtype=tf.int32)
        start = tf.random.uniform([], 0, num_frames - width + 1, dtype=tf.int32)
        idx = tf.range(num_frames)[:, None, None]
        mask = (idx >= start) & (idx < start + width)
        fill = tf.reduce_mean(x, axis=0, keepdims=True)
        return tf.where(mask, fill, x)

    x = tf.cond(do_time_mask, apply_time_mask, lambda: x)

    # 4. SpecAugment frequency-band mask (never mask C0 energy)
    num_coeffs = tf.shape(x)[1]
    do_freq_mask = tf.random.uniform([]) < 0.5

    def apply_freq_mask():
        col = tf.random.uniform([], 1, num_coeffs, dtype=tf.int32)
        c_idx = tf.range(num_coeffs)[None, :, None]
        mask = tf.equal(c_idx, col)
        return tf.where(mask, tf.zeros_like(x), x)

    x = tf.cond(do_freq_mask, apply_freq_mask, lambda: x)

    # 5. Gentle room noise jitter
    x = x + tf.random.normal(tf.shape(x), stddev=0.20)
    return x


def augment_mfcc(
    x: tf.Tensor,
    y: tf.Tensor,
    w: tf.Tensor,
) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    """Apply PDM mic simulation + SpecAugment to a single-task (x, y, w) sample."""
    return _augment_mfcc_tensor(x), y, w


def augment_multitask_mfcc(
    x: tf.Tensor,
    y_dict: dict[str, tf.Tensor],
    w_dict: dict[str, tf.Tensor],
) -> tuple[tf.Tensor, dict[str, tf.Tensor], dict[str, tf.Tensor]]:
    """Apply PDM mic simulation + SpecAugment to a multi-task (x, y_dict, w_dict) sample."""
    return _augment_mfcc_tensor(x), y_dict, w_dict


def make_train_dataset(
    X_train: np.ndarray,
    y_train: np.ndarray,
    class_weight_dict: dict[int, float],
    batch_size: int,
    seed: int,
    augment: bool = True,
) -> tf.data.Dataset:
    """Build a shuffled, weighted tf.data.Dataset with optional augmentation."""
    sample_weights = np.array(
        [class_weight_dict[int(lbl)] for lbl in y_train],
        dtype=np.float32,
    )
    ds = tf.data.Dataset.from_tensor_slices((X_train, y_train, sample_weights))
    ds = ds.shuffle(
        buffer_size=min(len(X_train), 10000),
        seed=seed,
        reshuffle_each_iteration=True,
    )
    if augment:
        ds = ds.map(augment_mfcc, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def make_multitask_dataset(
    X_cls: np.ndarray,
    y_cls: np.ndarray,
    cls_weights: np.ndarray,
    X_pre: np.ndarray,
    y_pre: np.ndarray,
    pre_weight: float,
    batch_size: int,
    seed: int,
    shuffle: bool = True,
    augment: bool = True,
) -> tf.data.Dataset:
    """Combine 4-class filler clips and binary pre-filler clips using per-head loss masks."""
    n_cls = len(X_cls)
    n_pre = len(X_pre)

    X_all = np.concatenate([X_cls, X_pre], axis=0).astype(np.float32)
    y_cls_all = np.concatenate([y_cls.astype(np.int32), np.zeros(n_pre, dtype=np.int32)])
    y_pre_all = np.concatenate(
        [np.zeros((n_cls, 1), dtype=np.float32), y_pre.reshape(-1, 1).astype(np.float32)]
    )

    w_cls_all = np.concatenate([cls_weights.astype(np.float32), np.zeros(n_pre, dtype=np.float32)])
    w_pre_all = np.concatenate(
        [np.zeros(n_cls, dtype=np.float32), np.full(n_pre, pre_weight, dtype=np.float32)]
    )

    # Interleave both datasets uniformly before creating tf.data.Dataset so every batch mixes both tasks
    if shuffle:
        perm = np.random.default_rng(seed).permutation(len(X_all))
        X_all = X_all[perm]
        y_cls_all = y_cls_all[perm]
        y_pre_all = y_pre_all[perm]
        w_cls_all = w_cls_all[perm]
        w_pre_all = w_pre_all[perm]

    ds = tf.data.Dataset.from_tensor_slices(
        (
            X_all,
            {"probs": y_cls_all, "pre_filler": y_pre_all},
            {"probs": w_cls_all, "pre_filler": w_pre_all},
        )
    )
    if shuffle:
        ds = ds.shuffle(
            buffer_size=len(X_all),
            seed=seed,
            reshuffle_each_iteration=True,
        )
    if augment:
        ds = ds.map(augment_multitask_mfcc, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def main():
    parser = argparse.ArgumentParser(description="Train the audio classifier")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ML_DIR / "datasets" / "raw",
        help="Folder containing one subfolder of .wav files per class",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ML_DIR / "artifacts",
        help="Folder where the trained model will be saved",
    )
    parser.add_argument(
        "--dummy",
        action="store_true",
        help="Train on fake generated data to test the pipeline",
    )
    parser.add_argument(
        "--npz",
        type=Path,
        default=None,
        help="Path to pre-split MFCC .npz file (e.g. from prepare_podcastfillers.py)",
    )
    parser.add_argument(
        "--prefiller-npz",
        type=Path,
        default=None,
        help="Optional pre-filler .npz file to enable multi-task early-warning training",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs from model.json",
    )
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Disable SpecAugment and time-shift training augmentation",
    )
    args = parser.parse_args()

    audio_config = load_config(ML_DIR / "configs" / "audio.json")
    model_config = load_config(ML_DIR / "configs" / "model.json")
    classes = model_config["classes"]

    # 1. Load data (pre-split .npz, fake dummy grids, or raw .wav folders)
    if args.npz is not None:
        print(f"Loading pre-split MFCC dataset from {args.npz}...")
        data = np.load(args.npz)
        X_train, y_train = data["X_train"], data["y_train"]
        X_val, y_val = data["X_val"], data["y_val"]
        X_test, y_test = data["X_test"], data["y_test"]
        epochs = args.epochs or model_config["epochs"]
    else:
        if args.dummy:
            print("Running in DUMMY mode with generated fake data...")
            X, y = make_dummy_data(audio_config, model_config)
            epochs = args.epochs or 25
        else:
            print(f"Loading .wav files from {args.data_dir}...")
            X, y = load_dataset(args.data_dir, audio_config, model_config)
            epochs = args.epochs or model_config["epochs"]

        print(f"Loaded {len(X)} clips with shape {X.shape[1:]}")

        # 2. Split into train (70%), val (15%), and test (15%)
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_dataset(
            X, y, model_config
        )

    print(f"Splits -> train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}")

    unique_classes = np.unique(y_train)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=unique_classes,
        y=y_train,
    )
    class_weight_dict = {int(c): float(w) for c, w in zip(unique_classes, weights)}
    print(f"Class weights: {class_weight_dict}")

    # 3. Build single-task or multi-task DS-CNN model
    input_shape = (
        audio_config["observation_frames"],
        audio_config["num_mfcc"],
        1,
    )
    multitask = args.prefiller_npz is not None
    if multitask:
        print(f"Loading pre-filler dataset from {args.prefiller_npz}...")
        pre_data = np.load(args.prefiller_npz)
        Xp_train, yp_train = pre_data["X_train"], pre_data["y_train"]
        Xp_val, yp_val = pre_data["X_val"], pre_data["y_val"]
        Xp_test, yp_test = pre_data["X_test"], pre_data["y_test"]
        print(
            f"Pre-filler splits -> train: {len(Xp_train)}, val: {len(Xp_val)}, test: {len(Xp_test)}"
        )
        model = build_multitask_model(
            input_shape=input_shape,
            num_classes=len(classes),
            learning_rate=model_config["learning_rate"],
        )
    else:
        model = build_model(
            input_shape=input_shape,
            num_classes=len(classes),
            learning_rate=model_config["learning_rate"],
        )

    # 4. Set up callbacks (save best brain + stop early if it stops improving)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = args.out_dir / "best_model.keras"

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_loss",
            save_best_only=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-5,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            start_from_epoch=12,
            restore_best_weights=True,
        ),
    ]

    # 5. Train the model (with balanced sample weights + PDM mic augmentation)
    use_augment = (not args.no_augment) and (not args.dummy)
    if multitask:
        cls_train_w = np.array(
            [class_weight_dict[int(lbl)] for lbl in y_train],
            dtype=np.float32,
        )
        cls_val_w = np.ones(len(y_val), dtype=np.float32)
        train_ds = make_multitask_dataset(
            X_train,
            y_train,
            cls_train_w,
            Xp_train,
            yp_train,
            pre_weight=1.5,
            batch_size=model_config["batch_size"],
            seed=model_config["random_seed"],
            shuffle=True,
            augment=use_augment,
        )
        val_ds = make_multitask_dataset(
            X_val,
            y_val,
            cls_val_w,
            Xp_val,
            yp_val,
            pre_weight=1.0,
            batch_size=model_config["batch_size"],
            seed=model_config["random_seed"],
            shuffle=False,
            augment=False,
        )
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs,
            callbacks=callbacks,
        )

        # 6. Evaluate BOTH heads honestly on their unseen speaker test sets
        best_model = keras.models.load_model(best_model_path)
        cls_out = best_model.predict(X_test, verbose=0)
        probs = cls_out["probs"]
        preds = np.argmax(probs, axis=1)
        test_acc = float(np.mean(preds == y_test))
        print(f"\n[Head 1: 4-Class Filler] Final Test Accuracy: {test_acc:.2%}")
        print("\nConfusion Matrix (rows = true label, cols = predicted label):")
        print(confusion_matrix(y_test, preds))
        print("\nDetailed Report:")
        print(classification_report(y_test, preds, target_names=classes, zero_division=0))

        pre_out = best_model.predict(Xp_test, verbose=0)
        pre_scores = pre_out["pre_filler"].reshape(-1)
        pre_preds = (pre_scores >= 0.5).astype(np.int32)
        pre_acc = float(np.mean(pre_preds == yp_test))
        pre_auc = float(roc_auc_score(yp_test, pre_scores))
        print(
            f"\n[Head 2: Pre-Filler Early Warning] Test Accuracy: {pre_acc:.2%} | ROC-AUC: {pre_auc:.4f}"
        )
        print("Confusion Matrix (rows = true [fluent, pre_filler]):")
        print(confusion_matrix(yp_test, pre_preds))
        print(
            classification_report(
                yp_test,
                pre_preds,
                target_names=["fluent", "pre_filler"],
                zero_division=0,
            )
        )
        print(f"Best multi-task model saved to: {best_model_path}")
        return

    train_ds = make_train_dataset(
        X_train,
        y_train,
        class_weight_dict=class_weight_dict,
        batch_size=model_config["batch_size"],
        seed=model_config["random_seed"],
        augment=use_augment,
    )
    model.fit(
        train_ds,
        validation_data=(X_val, y_val),
        epochs=epochs,
        callbacks=callbacks,
    )

    # 6. Test on the sealed final exam (X_test)
    best_model = keras.models.load_model(best_model_path)
    test_loss, test_acc = best_model.evaluate(X_test, y_test, verbose=0)
    print(f"\nFinal Test Loss: {test_loss:.4f} | Final Test Accuracy: {test_acc:.2%}")

    # Pick the highest probability out of the 4 Softmax outputs for each clip
    probs = best_model.predict(X_test, verbose=0)
    preds = np.argmax(probs, axis=1)

    print("\nConfusion Matrix (rows = true label, cols = predicted label):")
    print(confusion_matrix(y_test, preds))

    print("\nDetailed Report:")
    print(classification_report(y_test, preds, target_names=classes, zero_division=0))
    print(f"Best model saved to: {best_model_path}")


if __name__ == "__main__":
    main()