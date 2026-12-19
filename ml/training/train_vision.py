"""Train a small presentation-state CNN; evaluate on separate capture sessions.

Images must come from capture_vision.py: exact 96x96 grayscale sensor frames.
No claim of landmark tracking, emotion, eye contact, or general body understanding.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

LABELS = ("front_facing", "arms_crossed", "turned_away", "unknown", "looking_down")


def session_preprocessing(root, sessions):
    versions = set()
    for session in sessions:
        if not session or Path(session).name != session or session in {".", ".."}:
            raise ValueError("Sessions must be directory names, not paths")
        metadata = root / session / "session.json"
        if not metadata.exists():
            raise ValueError(f"Missing preprocessing provenance: {metadata}. Record a versioned session; do not guess its format.")
        version = json.loads(metadata.read_text()).get("preprocessing")
        if version not in {"native-gray96-v1", "rgb565240-gray96-v1"}:
            raise ValueError(f"Unsupported preprocessing in {metadata}")
        versions.add(version)
    if len(versions) != 1:
        raise ValueError("Capture sessions use different preprocessing versions")
    return versions.pop()
SUPPORTED_MICRO_OPS = {
    "CONV_2D", "DEPTHWISE_CONV_2D", "MAX_POOL_2D", "MEAN",
    "FULLY_CONNECTED", "SOFTMAX", "RESHAPE", "QUANTIZE",
}


def load_sessions(root, sessions, require_all=True):
    """A session may hold only some classes (e.g. 4-class or upright/down-only captures)."""
    images, labels = [], []
    for session in sessions:
        if not (root / session).is_dir():
            raise ValueError(f"Missing session directory: {root / session}")
        for label, name in enumerate(LABELS):
            paths = sorted((root / session / name).glob("*.png"))
            if not (root / session / name).is_dir():
                continue
            if len(paths) < 5:
                raise ValueError(f"Need at least 5 images in {root / session / name}")
            for path in paths:
                with Image.open(path) as image:
                    if image.size != (96, 96) or image.mode != "L":
                        raise ValueError(f"Expected original 96x96 grayscale capture: {path}")
                    images.append(np.asarray(image, dtype=np.float32)[..., None] / 255.0)
                labels.append(label)
    missing = [name for i, name in enumerate(LABELS) if i not in labels]
    if missing and require_all:
        raise ValueError(f"No images for {missing} in sessions {sessions}")
    return np.stack(images), np.asarray(labels, dtype=np.int32)


def widen(old, new):
    """Copy a checkpoint layer's weights into a same-shaped or wider (more classes) layer."""
    out = []
    for o, n in zip(old, new):
        if o.shape == n.shape:
            out.append(o.copy())
        elif o.shape[:-1] == n.shape[:-1] and o.shape[-1] < n.shape[-1]:
            w = n.copy()
            w[..., :o.shape[-1]] = o  # old classes keep their weights; new ones start fresh
            out.append(w)
        else:
            raise ValueError(f"Checkpoint layer {o.shape} does not fit {n.shape}")
    return out


def evaluate_int8(encoded, images, labels):
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(
        model_content=encoded,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF,
    )
    interpreter.allocate_tensors()
    ops = sorted({op["op_name"] for op in interpreter._get_ops_details() if op["op_name"] != "DELEGATE"})
    unsupported = sorted(set(ops) - SUPPORTED_MICRO_OPS)
    if unsupported:
        raise ValueError(f"Exported model uses ops not registered in VisionModel.cpp: {unsupported}")
    inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    scale, zero = inp["quantization"]
    out_scale, out_zero = out["quantization"]
    if tuple(inp["shape"]) != (1, 96, 96, 1) or tuple(out["shape"]) != (1, len(LABELS)):
        raise ValueError("Unexpected exported model tensor shapes")
    if inp["dtype"] != np.int8 or out["dtype"] != np.int8 or scale <= 0 or out_scale <= 0:
        raise ValueError("Export must have quantized INT8 input and output")
    matrix = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    accepted_matrix = np.zeros_like(matrix)
    for image, truth in zip(images, labels):
        # Match C++ round() for positive normalized input.
        quantized = np.clip(np.floor(image / scale + 0.5) + zero, -128, 127).astype(np.int8)
        interpreter.set_tensor(inp["index"], quantized[None])
        interpreter.invoke()
        probabilities = (interpreter.get_tensor(out["index"])[0].astype(np.float32) - out_zero) * out_scale
        prediction = int(np.argmax(probabilities))
        matrix[int(truth), prediction] += 1
        if probabilities[prediction] >= 0.8 and prediction != LABELS.index("unknown"):
            accepted_matrix[int(truth), prediction] += 1
    accepted = int(accepted_matrix.sum())
    return {
        "count": len(labels), "int8_accuracy": float(matrix.trace() / matrix.sum()),
        "confusion_matrix_true_rows": matrix.tolist(),
        "accepted_confusion_matrix_at_0_8": accepted_matrix.tolist(),
        "accepted_fraction_at_0_8": accepted / len(labels),
        "accepted_accuracy_at_0_8": float(accepted_matrix.trace() / accepted) if accepted else None,
        "ops": ops,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("ml/datasets/vision"))
    parser.add_argument("--train", nargs="+", required=True, help="Training session names")
    parser.add_argument("--validation", nargs="+", required=True, help="Separate validation sessions")
    parser.add_argument("--test", nargs="+", default=[], help="Optional test sessions; omit during model development")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=10, help="Early-stop patience; raise it when tiny validation sets make val_loss noisy")
    parser.add_argument("--monitor", choices=("val_loss", "val_accuracy"), default="val_loss",
                        help="Metric that picks the kept epoch; val_accuracy is steadier on tiny validation sets")
    parser.add_argument("--init-from", type=Path, help="Fine-tune from a .keras checkpoint (may have fewer classes)")
    args = parser.parse_args()
    groups = [set(args.train), set(args.validation), set(args.test)]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
        parser.error("Train, validation, and test must use disjoint capture sessions")
    if not 1 <= args.epochs <= 300:
        parser.error("Epochs must be 1–300")
    # Check data before importing TensorFlow or creating export files.
    preprocessing = session_preprocessing(args.data, args.train + args.validation + args.test)
    train_x, train_y = load_sessions(args.data, args.train)
    val_x, val_y = load_sessions(args.data, args.validation)
    import tensorflow as tf

    tf.keras.utils.set_random_seed(635)
    def build_model(batch_size=None):
        return tf.keras.Sequential([
            tf.keras.layers.Input((96, 96, 1), batch_size=batch_size),
            tf.keras.layers.Conv2D(8, 3, strides=2, padding="same", activation="relu"),
            tf.keras.layers.Conv2D(16, 3, strides=2, padding="same", activation="relu"),
            tf.keras.layers.Conv2D(24, 3, strides=2, padding="same", activation="relu"),
            # Preserve coarse spatial layout with static Reshape so TFLite avoids SHAPE/PACK ops.
            tf.keras.layers.Reshape((12 * 12 * 24,)),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(len(LABELS), activation="softmax"),
        ])

    model = build_model()
    if args.init_from:
        old = tf.keras.models.load_model(args.init_from)
        if len(old.layers) != len(model.layers):
            raise ValueError("Checkpoint architecture does not match build_model()")
        for new_layer, old_layer in zip(model.layers, old.layers):
            new_layer.set_weights(widen(old_layer.get_weights(), new_layer.get_weights()))
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    counts = np.bincount(train_y, minlength=len(LABELS))
    # Augment training batches only. None of these transformations is exported.
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomTranslation(0.06, 0.06, fill_mode="nearest"),
        tf.keras.layers.RandomZoom(0.1, 0.1, fill_mode="nearest"),
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomContrast(0.15),
    ])
    def augment(images, labels):
        images = augmentation(images, training=True)
        images += tf.random.uniform((tf.shape(images)[0], 1, 1, 1), -0.08, 0.08)
        return tf.clip_by_value(images, 0.0, 1.0), labels
    batches = (tf.data.Dataset.from_tensor_slices((train_x, train_y))
               .shuffle(len(train_x), seed=635).batch(16).map(augment).prefetch(1))
    history = model.fit(batches, validation_data=(val_x, val_y), epochs=args.epochs,
              class_weight={i: len(train_y)/(len(LABELS)*int(n)) for i, n in enumerate(counts)},
              verbose=2,
              callbacks=[tf.keras.callbacks.EarlyStopping(monitor=args.monitor, patience=args.patience,
                                                          restore_best_weights=True)])
    export_model = build_model(batch_size=1)
    export_model.set_weights(model.get_weights())
    converter = tf.lite.TFLiteConverter.from_keras_model(export_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    # Interleave classes for representative quantization; train captures only.
    indices = np.random.default_rng(635).permutation(len(train_x))[:200]
    converter.representative_dataset = lambda: ([train_x[i:i+1]] for i in indices)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    encoded = converter.convert()
    report = {
        "labels": LABELS, "train_sessions": args.train, "validation_sessions": args.validation,
        "init_from": str(args.init_from) if args.init_from else None,
        "test_sessions": args.test, "test_count": 0,
        "validation": evaluate_int8(encoded, val_x, val_y), "model_bytes": len(encoded),
        "model_sha256": hashlib.sha256(encoded).hexdigest(),
        "preprocessing": preprocessing,
        "input_normalization": "sensor_grayscale_uint8 / 255.0",
        "architecture": f"conv8-conv16-conv24-reshape-dense16-softmax{len(LABELS)}",
        "training_history": history.history,
        "augmentation": "Training-only translation, zoom, horizontal flip, contrast and brightness",
        "scope": "Internal fixed-camera pilot; participant/session provenance determines generalization claims",
        "hardware_latency_ms": None, "hardware_validated": False,
    }
    if args.test:
        test_x, test_y = load_sessions(args.data, args.test, require_all=False)
        result = evaluate_int8(encoded, test_x, test_y)
        report["test_count"] = result.pop("count")
        report.update(result)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save(args.output / "vision.keras")
    (args.output / "vision.tflite").write_bytes(encoded)
    rows = [", ".join(f"0x{x:02x}" for x in encoded[i:i+16]) for i in range(0, len(encoded), 16)]
    (args.output / "vision_model_data.h").write_text(
        '#pragma once\n#define VISION_MODEL_PREPROCESSING "' + preprocessing + '"\n// Generated by ml/training/train_vision.py; labels: ' + ", ".join(LABELS) +
        "\nalignas(16) const unsigned char g_vision_model_data[] = {\n" + ",\n".join(rows) + "\n};\n")
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
