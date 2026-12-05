from tensorflow import keras
from tensorflow.keras import layers


def _ds_conv_block(
    x: keras.KerasTensor,
    filters: int,
    pool_size: tuple[int, int] | None = None,
) -> keras.KerasTensor:
    """Depthwise-separable Conv2D block for compact embedded audio models."""
    x = layers.DepthwiseConv2D((3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(filters, (1, 1), use_bias=False)(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.ReLU()(x)

    if pool_size is not None:
        x = layers.MaxPooling2D(pool_size)(x)

    return x


def _build_backbone(inputs: keras.KerasTensor) -> keras.KerasTensor:
    """Shared 5-block depthwise-separable CNN audio feature extractor."""
    # Block 1: pool across time (2, 1) so all 13 MFCC frequency columns stay sharp
    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((2, 1))(x)

    # Blocks 2-5: depthwise-separable layers capture richer speech/filler patterns
    x = _ds_conv_block(x, 64, pool_size=(2, 2))
    x = _ds_conv_block(x, 96, pool_size=(2, 1))
    x = _ds_conv_block(x, 128)
    x = _ds_conv_block(x, 128)
    return layers.GlobalAveragePooling2D(name="backbone_gap")(x)


def build_model(
    input_shape: tuple[int, int, int],
    num_classes: int,
    learning_rate: float = 0.001,
) -> keras.Model:
    inputs = keras.Input(shape=input_shape)
    gap = _build_backbone(inputs)

    # Classification head (64-dim "embedding" layer is exported for on-device adaptation)
    x = layers.Dropout(0.3)(gap)
    x = layers.Dense(64, activation="relu", name="embedding")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="probs")(x)

    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_multitask_model(
    input_shape: tuple[int, int, int],
    num_classes: int,
    learning_rate: float = 0.001,
) -> keras.Model:
    """Shared DS-CNN backbone with two heads: 4-class filler probs + pre-filler early warning."""
    inputs = keras.Input(shape=input_shape)
    gap = _build_backbone(inputs)

    # Head 1: 4-class silence/speech/uh/um classifier + 64-dim voice embedding
    cls_x = layers.Dropout(0.3)(gap)
    cls_x = layers.Dense(64, activation="relu", name="embedding")(cls_x)
    cls_x = layers.Dropout(0.2)(cls_x)
    probs = layers.Dense(num_classes, activation="softmax", name="probs")(cls_x)

    # Head 2: binary pre-filler early-warning predictor (trained on windows before uh/um)
    pre_x = layers.Dropout(0.25)(gap)
    pre_x = layers.Dense(16, activation="relu", name="prefiller_hidden")(pre_x)
    pre_filler = layers.Dense(1, activation="sigmoid", name="pre_filler")(pre_x)

    model = keras.Model(
        inputs=inputs,
        outputs={"probs": probs, "pre_filler": pre_filler},
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss={
            "probs": "sparse_categorical_crossentropy",
            "pre_filler": "binary_crossentropy",
        },
        metrics={
            "probs": ["accuracy"],
            "pre_filler": ["accuracy"],
        },
    )
    return model
