"""MNIST with GraphSimplePCN (784-512-512-10, sigmoid hidden layers, cross-entropy output).

Usage: python examples/mnist.py [seed] [epochs] [settling_steps] [cpu|cuda]

Batch 250, AdamW lr=0.00373 decaying 0.94 per epoch, the setup the jpc comparison in
experiments/benchmark_jpc_mnist.py uses. Accuracy is read from one forward pass on the test set.
"""
import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("GOMP_SPINCOUNT", "0")

import sys
from time import perf_counter

import numpy as np
from mnist_data import load_mnist

from deepity import GraphSimplePCN
from deepity.layer import Linear, Sigmoid


def accuracy(net, X, labels, batch_size):
    correct = 0
    total = 0
    for i in range(0, len(X) - batch_size + 1, batch_size):
        pred = np.argmax(net.predict(X[i:i + batch_size]), axis=1)
        correct += int(np.sum(pred == labels[i:i + batch_size]))
        total += batch_size
    return 100.0 * correct / total


def main() -> None:
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    device = sys.argv[4] if len(sys.argv) > 4 else "cpu"

    X_train, Y_train, X_test, y_test = load_mnist()
    batch_size = 250
    lr = 0.00373
    decay = 0.94

    net = GraphSimplePCN(
        Linear(784, 512), Sigmoid(),
        Linear(512, 512), Sigmoid(),
        Linear(512, 10),
        batch_size=batch_size,
        device=device,
    ).configure(learning_rate=lr, inference_rate=0.091, lmbda=0.0, optimizer="ADAMW",
                use_cross_entropy=True, seed=seed)

    rng = np.random.default_rng(seed)
    n_batches = len(X_train) // batch_size
    start = perf_counter()
    for epoch in range(epochs):
        net.set_learning_rate(lr * decay ** epoch)
        order = rng.permutation(len(X_train))
        for b in range(n_batches):
            idx = order[b * batch_size:(b + 1) * batch_size]
            net.train_step(X_train[idx], Y_train[idx], steps)
        acc = accuracy(net, X_test, y_test, batch_size)
        print(f"Epoch {epoch + 1}/{epochs} | Time: {perf_counter() - start:.1f}s | Test acc: {acc:.2f}%")

    print(f"\nTrain time: {perf_counter() - start:.1f}s")
    print(f"Final test accuracy: {accuracy(net, X_test, y_test, batch_size):.2f}%")


if __name__ == "__main__":
    main()
