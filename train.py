import argparse
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# CIFAR-10 labels
CLASS_NAMES = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]

def build_model(num_classes=10):
    inputs = keras.Input(shape=(32, 32, 3))
    x = layers.Rescaling(1./255)(inputs)

    # Block 1
    x = layers.Conv2D(32, 3, padding="same", activation=None)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(32, 3, padding="same", activation=None)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.25)(x)

    # Block 2
    x = layers.Conv2D(64, 3, padding="same", activation=None)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(64, 3, padding="same", activation=None)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.25)(x)

    # Block 3
    x = layers.Conv2D(128, 3, padding="same", activation=None)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(128, 3, padding="same", activation=None)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="cifar10_cnn")
    return model

def get_datasets(augment=True, batch_size=128):
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
    y_train = y_train.flatten()
    y_test = y_test.flatten()

    AUTOTUNE = tf.data.AUTOTUNE

    def preprocess(x, y):
        x = tf.cast(x, tf.float32)  # Rescaling layer in model handles normalization
        y = tf.cast(y, tf.int32)
        return x, y

    def augment_fn(x, y):
        x = tf.image.random_flip_left_right(x)
        x = tf.image.resize_with_crop_or_pad(x, 36, 36)
        x = tf.image.random_crop(x, size=(32, 32, 3))
        return x, y

    ds_train = tf.data.Dataset.from_tensor_slices((x_train, y_train)).shuffle(10000).map(preprocess, num_parallel_calls=AUTOTUNE)
    if augment:
        ds_train = ds_train.map(augment_fn, num_parallel_calls=AUTOTUNE)
    ds_train = ds_train.batch(batch_size).prefetch(AUTOTUNE)

    ds_test = tf.data.Dataset.from_tensor_slices((x_test, y_test)).map(preprocess, num_parallel_calls=AUTOTUNE).batch(batch_size).prefetch(AUTOTUNE)
    return ds_train, ds_test

def main():
    parser = argparse.ArgumentParser(description="Train a CNN on CIFAR-10")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--no-augment", action="store_true", help="Disable data augmentation")
    parser.add_argument("--out-dir", type=str, default="runs/exp1")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    ds_train, ds_test = get_datasets(augment=not args.no_augment, batch_size=args.batch_size)
    model = build_model(num_classes=10)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Callbacks
    ckpt_path = os.path.join(args.out_dir, "best_model.keras")
    callbacks = [
        keras.callbacks.ModelCheckpoint(ckpt_path, monitor="val_accuracy", save_best_only=True, mode="max"),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
        keras.callbacks.CSVLogger(os.path.join(args.out_dir, "history.csv"))
    ]

    history = model.fit(
        ds_train,
        epochs=args.epochs,
        validation_data=ds_test,
        callbacks=callbacks,
        verbose=1,
    )

    # Evaluate and save final
    test_loss, test_acc = model.evaluate(ds_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f} | Test loss: {test_loss:.4f}")
    final_model_path = os.path.join(args.out_dir, "final_model.keras")
    model.save(final_model_path)
    print(f"Saved final model to: {final_model_path}")
    print(f"Best (checkpointed) model at: {ckpt_path}")

if __name__ == "__main__":
    main()
