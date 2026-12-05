import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras

from training.dataset import load_config, load_dataset, split_dataset
from training.model import build_model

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


def augment_mfcc(
    x: tf.Tensor,
    y: tf.Tensor,
    w: tf.Tensor,
) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    """Apply time shift, SpecAugment masks, and light noise during training."""
    shift = tf.random.uniform([], -4, 5, dtype=tf.int32)
    x = tf.roll(x, shift=shift, axis=0)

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

    num_coeffs = tf.shape(x)[1]
    do_freq_mask = tf.random.uniform([]) < 0.5

    def apply_freq_mask():
        col = tf.random.uniform([], 1, num_coeffs, dtype=tf.int32)
        c_idx = tf.range(num_coeffs)[None, :, None]
        mask = tf.equal(c_idx, col)
        return tf.where(mask, tf.zeros_like(x), x)

    x = tf.cond(do_freq_mask, apply_freq_mask, lambda: x)
    x = x + tf.random.normal(tf.shape(x), stddev=0.15)
    return x, y, w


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

    # 3. Build the tiny CNN model
    input_shape = (
        audio_config["observation_frames"],
        audio_config["num_mfcc"],
        1,
    )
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

    # 5. Train the model (with balanced sample weights + optional SpecAugment)
    use_augment = (not args.no_augment) and (not args.dummy)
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