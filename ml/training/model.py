from tensorflow import keras
from tensorflow.keras import layers


def build_model(
    input_shape: tuple[int, int, int],
    num_classes: int,
    learning_rate: float = 0.001,
) -> keras.Model:
    model = keras.Sequential(
        [
            keras.Input(shape=input_shape),

            # Block 1: spot simple shapes in the (50, 13) MFCC picture
            layers.Conv2D(16, (3, 3), padding="same", use_bias=False),
            layers.BatchNormalization(momentum=0.9),
            layers.ReLU(),
            layers.MaxPooling2D((2, 2)),

            # Block 2: combine simple shapes into sound patterns
            layers.Conv2D(32, (3, 3), padding="same", use_bias=False),
            layers.BatchNormalization(momentum=0.9),
            layers.ReLU(),
            layers.MaxPooling2D((2, 2)),

            # Block 3: refine patterns
            layers.Conv2D(32, (3, 3), padding="same", use_bias=False),
            layers.BatchNormalization(momentum=0.9),
            layers.ReLU(),

            # Summarize clues, prevent memorizing, and make the 4-way guess
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.3),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model