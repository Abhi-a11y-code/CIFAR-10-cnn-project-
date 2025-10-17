import argparse
import os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras

CLASS_NAMES = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]

def load_and_prep(path):
    img = Image.open(path).convert("RGB")
    img = img.resize((32, 32))
    arr = np.array(img).astype("float32")
    return arr  # model has internal Rescaling layer

def evaluate(model_path):
    model = keras.models.load_model(model_path)
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
    y_test = y_test.flatten()
    x_test = x_test.astype("float32")
    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Eval on test set -> accuracy: {acc:.4f}, loss: {loss:.4f}")

def predict(model_path, image_paths):
    model = keras.models.load_model(model_path)
    batch = np.stack([load_and_prep(p) for p in image_paths], axis=0)
    probs = model.predict(batch, verbose=0)
    preds = np.argmax(probs, axis=1)
    for p, cls_idx in zip(image_paths, preds):
        print(f"{p} -> {CLASS_NAMES[cls_idx]} (prob={probs[image_paths.index(p), cls_idx]:.3f})")

def main():
    parser = argparse.ArgumentParser(description="Evaluate or run predictions with a saved CIFAR-10 model")
    parser.add_argument("--model", type=str, required=True, help="Path to .keras model")
    parser.add_argument("--evaluate", action="store_true", help="Run evaluation on CIFAR-10 test set")
    parser.add_argument("--images", nargs="*", help="Paths to images for prediction")
    args = parser.parse_args()

    if args.evaluate:
        evaluate(args.model)
    if args.images:
        predict(args.model, args.images)
    if not args.evaluate and not args.images:
        print("Nothing to do. Use --evaluate and/or --images <paths>.")

if __name__ == "__main__":
    main()
