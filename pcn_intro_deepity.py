"""
PyDeepity port of "Introduction to Predictive Coding Networks for Machine Learning"
(Stenlund, arXiv 2506.06332), kept faithful to the paper's notebook, including its
test-time use of the true label (the mistake), so the two can be compared on
accuracy and wall time.

The paper's net is generative (latents predict the image) and Deepity's is a
discriminative chain, so the model is flipped: image clamped at the bottom, label
clamped at the output. x3 plays the paper's top latent, the last 10->10 layer its readout.

    python pcn_intro_deepity.py                  # paper's settings, 4 epochs
    python pcn_intro_deepity.py --max-batches 3  # quick smoke test
"""
import os

os.environ.setdefault("OMP_WAIT_POLICY", "ACTIVE")
os.environ.setdefault("GOMP_SPINCOUNT", "300000000")

import argparse
import pickle
from time import perf_counter

import numpy as np

from deepity import SimplePCN
from deepity.layer import Linear, ReLU

BATCH, ETA_INFER, ETA_LEARN, T_INFER, T_LEARN = 500, 0.05, 0.005, 50, 500
MEAN = np.array([0.4914, 0.4822, 0.4465], np.float32).reshape(1, 3, 1)
STD = np.array([0.2470, 0.2435, 0.2616], np.float32).reshape(1, 3, 1)


def load_cifar(root="data/cifar-10-batches-py"):
    def batch(name):
        with open(os.path.join(root, name), "rb") as f:
            d = pickle.load(f, encoding="bytes")
        return d[b"data"].astype(np.float32) / 255.0, np.array(d[b"labels"])

    train = [batch(f"data_batch_{i}") for i in range(1, 6)]
    X = np.concatenate([x for x, _ in train]); y = np.concatenate([y for _, y in train])
    Xt, yt = batch("test_batch")
    norm = lambda a: ((a.reshape(-1, 3, 1024) - MEAN) / STD).reshape(-1, 3072).astype(np.float32)
    return norm(X), y, norm(Xt), yt


def build(seed):
    # ReLU after a Linear acts on that layer's own latent, so x1 and x2 are rectified, x3 and x0 are not.
    net = SimplePCN(Linear(3072, 1000), Linear(1000, 500), ReLU(), Linear(500, 10), ReLU(), Linear(10, 10), batch_size=BATCH)
    net.configure(learning_rate=ETA_LEARN, inference_rate=ETA_INFER, lmbda=0.0, optimizer="SGD", seed=seed)
    rng = np.random.default_rng(seed)
    for layer in net.layers[:-1]:  # Xavier uniform, as in the paper
        out_n, in_n = layer.output_size, layer.input_size
        bound = np.sqrt(6.0 / (in_n + out_n))
        layer.set_weights(rng.uniform(-bound, bound, (out_n, in_n)).astype(np.float32))
        layer.set_biases(np.zeros(out_n, np.float32))
    return net


def start_batch(net, x, rng):
    """Image clamped at the bottom, hidden latents ~ N(0,1) and free (the paper's init)."""
    net.reset_state()
    net.clamp_input(x)
    for layer in net.layers[1:-1]:
        layer.clamp_state(rng.standard_normal((BATCH, layer.input_size)).astype(np.float32))
        layer.unclamp_state()


def settle(net, steps):
    for _ in range(steps):
        net.calculate_state(False)
        net.update_state()


def train(net, X, y, epochs, max_batches, seed):
    rng = np.random.default_rng(seed)
    n = len(X) // BATCH
    for epoch in range(epochs):
        order = rng.permutation(len(X))
        t0, energy = perf_counter(), 0.0
        for b in range(n if max_batches is None else min(n, max_batches)):
            idx = order[b * BATCH:(b + 1) * BATCH]
            start_batch(net, X[idx], rng)
            net.layers[-1].clamp_state(np.eye(10, dtype=np.float32)[y[idx]])
            settle(net, T_INFER)
            for _ in range(T_LEARN):  # same frozen latents, one weight update per step
                energy = net.calculate_state(True)
                net.update_weights()
            net.layers[-1].unclamp_state()
        print(f"epoch {epoch + 1}/{epochs}: {perf_counter() - t0:7.1f}s   last-step energy {energy:.4f}", flush=True)


def evaluate(net, X, y, rng, give_label, max_batches):
    """Readout is yhat = W_out x3 + b. give_label=True is the paper's test: the true label is clamped."""
    top1 = top3 = total = 0
    for b in range(len(X) // BATCH if max_batches is None else max_batches):
        xs, ys = X[b * BATCH:(b + 1) * BATCH], y[b * BATCH:(b + 1) * BATCH]
        start_batch(net, xs, rng)
        if give_label:
            net.layers[-1].clamp_state(np.eye(10, dtype=np.float32)[ys])
        settle(net, T_INFER)
        pen = net.layers[-2]
        yhat = np.asarray(pen.beliefs).reshape(BATCH, 10) @ np.asarray(pen.weights).reshape(10, 10).T + np.asarray(pen.biases)
        if give_label:
            net.layers[-1].unclamp_state()
        top1 += int((yhat.argmax(1) == ys).sum())
        top3 += int((np.argsort(-yhat, 1)[:, :3] == ys[:, None]).any(1).sum())
        total += BATCH
    return top1 / total, top3 / total


def main():
    global ETA_INFER, ETA_LEARN, T_LEARN
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--max-batches", type=int, default=None, help="limit batches per epoch/test (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eta-infer", type=float, default=ETA_INFER)
    ap.add_argument("--eta-learn", type=float, default=ETA_LEARN)
    ap.add_argument("--t-learn", type=int, default=T_LEARN, help="weight updates per batch on frozen latents")
    a = ap.parse_args()
    ETA_INFER, ETA_LEARN, T_LEARN = a.eta_infer, a.eta_learn, a.t_learn

    X, y, Xt, yt = load_cifar()
    net = build(a.seed)
    t0 = perf_counter()
    train(net, X, y, a.epochs, a.max_batches, a.seed)
    print(f"training total: {perf_counter() - t0:.1f}s   (paper's notebook: about 130s/epoch on an L4 GPU)")
    rng = np.random.default_rng(a.seed + 1)
    for label, give in (("true label given (the paper's test)", True), ("label withheld (honest)", False)):
        t1, t3 = evaluate(net, Xt, yt, rng, give, a.max_batches)
        print(f"test, {label:36s} top-1 {t1 * 100:6.2f}%   top-3 {t3 * 100:6.2f}%")


if __name__ == "__main__":
    main()
