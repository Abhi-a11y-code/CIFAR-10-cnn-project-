# CIFAR-10 CNN (TensorFlow/Keras)

A minimal, production-ready image classification project using a Convolutional Neural Network (CNN) on the CIFAR-10 dataset.

## 1) Set up (Windows/macOS/Linux)

```bash
# (Recommended) Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> If you have an NVIDIA GPU and want acceleration, install a GPU-enabled TensorFlow per the official guide: https://www.tensorflow.org/install

## 2) Train

```bash
python train.py --epochs 20 --batch-size 128 --out-dir runs/exp1
```
Optional flags:
- `--no-augment` to disable data augmentation.
- `--lr 0.001` to set learning rate.

This will:
- Download CIFAR-10 automatically
- Train a CNN
- Save the best model to `runs/exp1/best_model.keras`
- Save a final model to `runs/exp1/final_model.keras`

## 3) Evaluate

The training script prints test accuracy at the end. You can also re-evaluate a saved model:

```bash
python predict.py --model runs/exp1/best_model.keras --evaluate
```

## 4) Predict on your own image(s)

Provide one or multiple image paths; images are resized to 32×32:

```bash
python predict.py --model runs/exp1/best_model.keras --images path/to/img1.jpg path/to/img2.png
```

## 5) Troubleshooting

- If TensorFlow fails to import, ensure your Python is 3.9–3.11 and try reinstalling: `pip install --upgrade tensorflow`.
- On Windows, if Visual C++ build tools are missing, install the Desktop C++ tools from Microsoft.
- GPU users: verify CUDA/cuDNN compatibility per TF docs.

---

**Classes**: `airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck`
