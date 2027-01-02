"""MNIST with ConvolutionalPCN (three strided convolutions and a 1x1 readout, batch 250).

Usage: python examples/mnist_convpcn.py [seed] [epochs] [settling_steps] [cpu|cuda]
"""
import sys
from time import perf_counter

import numpy as np
from mnist_data import load_mnist

from deepity import ConvolutionalPCN
from deepity.layer import Convolution, ReLU


def main() -> None:
    SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    DEVICE = sys.argv[4] if len(sys.argv) > 4 else "cpu"

    X_train, Y_train, X_test, y_test = load_mnist()
    BATCH_SIZE = 250

    net = ConvolutionalPCN(
        Convolution(16, 4, 4, stride_h=2, stride_w=2, pad_h=1, pad_w=1),
        ReLU(),
        Convolution(32, 4, 4, stride_h=2, stride_w=2, pad_h=1, pad_w=1),
        ReLU(),
        Convolution(128, 7, 7, stride_h=1, stride_w=1, pad_h=0, pad_w=0),
        ReLU(),
        Convolution(10, 1, 1, stride_h=1, stride_w=1, pad_h=0, pad_w=0),
        input_shape=(1, 28, 28),
        batch_size=BATCH_SIZE,
        device=DEVICE,
    )
    net.configure(learning_rate=0.005, inference_rate=0.1, precision_rate=0.0, lmbda=1e-4, projection=True, seed=SEED)

    rng = np.random.default_rng(SEED)
    n_batches = len(X_train) // BATCH_SIZE
    start = perf_counter()
    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_train))
        correct = 0
        for b in range(n_batches):
            idx = order[b * BATCH_SIZE:(b + 1) * BATCH_SIZE]
            net.train_step(X_train[idx], Y_train[idx], STEPS)
        for b in range(10):
            idx = order[b * BATCH_SIZE:(b + 1) * BATCH_SIZE]
            correct += np.sum(np.argmax(net.predict(X_train[idx]), axis=1) == np.argmax(Y_train[idx], axis=1))
        print(f"Epoch {epoch + 1}/{EPOCHS} | Time: {perf_counter() - start:.1f}s | Acc: {100.0 * correct / (10 * BATCH_SIZE):.2f}%")

    correct = total = 0
    for i in range(0, len(X_test) - BATCH_SIZE + 1, BATCH_SIZE):
        pred = np.argmax(net.predict(X_test[i:i + BATCH_SIZE]), axis=1)
        correct += np.sum(pred == y_test[i:i + BATCH_SIZE])
        total += BATCH_SIZE
    print(f"\nConvolutionalPCN test accuracy: {100.0 * correct / total:.2f}%")


if __name__ == "__main__":
    main()
