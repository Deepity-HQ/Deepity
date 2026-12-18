"""
NumPy prototype of bidirectional predictive coding (bPC), Oliviers, Tang & Bogacz, arXiv 2505.23415.

One energy holds both directions: top-down errors (weight alpha_gen) and bottom-up errors
(alpha_disc). alpha_gen=0 gives discriminative PC, alpha_disc=0 gives generative PC, so the
same code produces the paper's three unidirectional-vs-bidirectional comparison on MNIST.

    python bpc_prototype.py --alpha-gen 0.01 --alpha-disc 1     # bPC
    python bpc_prototype.py --alpha-gen 0    --alpha-disc 1     # discPC
    python bpc_prototype.py --alpha-gen 1    --alpha-disc 0     # genPC
"""
import argparse
import gzip
from time import perf_counter

import numpy as np

SIZES = [784, 256, 256, 10]
LEAKY = (lambda a: np.where(a > 0, a, 0.01 * a), lambda a: np.where(a > 0, 1.0, 0.01).astype(np.float32))
TANH = (np.tanh, lambda a: 1.0 - np.tanh(a) ** 2)
IDENT = (lambda a: a, lambda a: np.ones_like(a))
ACT_UP = [LEAKY, LEAKY, IDENT]   # x[i] -> x[i+1]
ACT_DN = [TANH, LEAKY, LEAKY]    # x[i+1] -> x[i]; tanh keeps the image prediction in [-1, 1]


def load_mnist(root="data"):
    def idx(name, off):
        with gzip.open(f"{root}/{name}", "rb") as f:
            return np.frombuffer(f.read(), np.uint8, offset=off)
    X = lambda n: idx(n, 16).reshape(-1, 784).astype(np.float32) / 127.5 - 1.0
    return X("train-images-idx3-ubyte.gz"), idx("train-labels-idx1-ubyte.gz", 8), X("t10k-images-idx3-ubyte.gz"), idx("t10k-labels-idx1-ubyte.gz", 8)


class BPC:
    def __init__(self, alpha_gen, alpha_disc, lr_x, lr, wd, seed):
        self.ag, self.ad, self.lr_x, self.lr, self.wd = alpha_gen, alpha_disc, lr_x, lr, wd
        rng = np.random.default_rng(seed)
        init = lambda o, i: rng.uniform(-1 / np.sqrt(i), 1 / np.sqrt(i), (o, i)).astype(np.float32)
        n = len(SIZES) - 1
        self.V = [init(SIZES[i + 1], SIZES[i]) for i in range(n)]
        self.bV = [np.zeros(SIZES[i + 1], np.float32) for i in range(n)]
        self.W = [init(SIZES[i], SIZES[i + 1]) for i in range(n)]
        self.bW = [np.zeros(SIZES[i], np.float32) for i in range(n)]
        self.params = self.V + self.bV + self.W + self.bW
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def up(self, i, x):
        a = x @ self.V[i].T + self.bV[i]
        return a, ACT_UP[i][0](a)

    def dn(self, i, x):
        a = x @ self.W[i].T + self.bW[i]
        return a, ACT_DN[i][0](a)

    def init_states(self, x0, x_top=None, bottom_up=True):
        """Feedforward sweep (bottom-up) when disc weights are active, else a top-down sweep."""
        ref = x0 if x0 is not None else x_top
        assert ref is not None
        B = len(ref)
        x = [np.zeros((B, s), np.float32) for s in SIZES]
        if x0 is not None: x[0] = x0
        if x_top is not None: x[-1] = x_top
        if bottom_up:
            for i in range(len(SIZES) - 1):
                if i + 1 == len(SIZES) - 1 and x_top is not None: break
                x[i + 1] = self.up(i, x[i])[1]
        elif self.ag > 0:
            for i in reversed(range(len(SIZES) - 1)):
                if i == 0 and x0 is not None: break
                x[i] = self.dn(i, x[i + 1])[1]
        return x

    def errors(self, x):
        n = len(SIZES) - 1
        a_up, e_up, a_dn, e_dn = [], [np.zeros(0, np.float32)] * (n + 1), [], [np.zeros(0, np.float32)] * (n + 1)  # filled below
        for i in range(n):
            a, p = self.up(i, x[i]); a_up.append(a); e_up[i + 1] = self.ad * (x[i + 1] - p)
            a, p = self.dn(i, x[i + 1]); a_dn.append(a); e_dn[i] = self.ag * (x[i] - p)
        return a_up, e_up, a_dn, e_dn

    def infer(self, x, free, steps):
        n = len(SIZES) - 1
        for _ in range(steps):
            a_up, e_up, a_dn, e_dn = self.errors(x)
            grad = {}
            for i in free:
                g = np.zeros_like(x[i])
                if i <= n - 1: g += e_dn[i]
                if i >= 1: g += e_up[i]
                if i >= 1: g -= (ACT_DN[i - 1][1](a_dn[i - 1]) * e_dn[i - 1]) @ self.W[i - 1]
                if i <= n - 1: g -= (ACT_UP[i][1](a_up[i]) * e_up[i + 1]) @ self.V[i]
                grad[i] = g
            for i in free: x[i] = x[i] - self.lr_x * grad[i]
        return x

    def grads(self, x):
        n = len(SIZES) - 1
        a_up, e_up, a_dn, e_dn = self.errors(x)
        B = len(x[0]); gV, gbV, gW, gbW = [], [], [], []
        for i in range(n):
            du = ACT_UP[i][1](a_up[i]) * e_up[i + 1]; gV.append(-du.T @ x[i] / B); gbV.append(-du.mean(0))
            dd = ACT_DN[i][1](a_dn[i]) * e_dn[i]; gW.append(-dd.T @ x[i + 1] / B); gbW.append(-dd.mean(0))
        return gV + gbV + gW + gbW

    def energy(self, x):
        _, e_up, _, e_dn = self.errors(x)
        up = sum((e ** 2).sum() for e in e_up[1:]) / self.ad if self.ad else 0.0
        dn = sum((e ** 2).sum() for e in e_dn[:-1]) / self.ag if self.ag else 0.0
        return 0.5 * (up + dn)

    def learn(self, x):
        self.t += 1
        for k, (p, g) in enumerate(zip(self.params, self.grads(x))):
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            p -= self.lr * (self.m[k] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[k] / (1 - 0.999 ** self.t)) + 1e-8)
            if p.ndim == 2: p *= 1 - self.lr * self.wd

    def train_batch(self, img, lab, steps):
        x = self.init_states(img, lab, bottom_up=self.ad > 0)
        self.infer(x, [1, 2], steps)
        self.learn(x)

    def classify(self, img, steps):
        x = self.init_states(img, None, bottom_up=self.ad > 0)
        return self.infer(x, [1, 2, 3], steps)[3]

    def generate(self, lab, steps):
        x = self.init_states(None, lab, bottom_up=False)
        return self.infer(x, [0, 1, 2], steps)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha-gen", type=float, default=0.01)
    ap.add_argument("--alpha-disc", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--T-eval", type=int, default=100)
    ap.add_argument("--lr-x", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    X, y, Xt, yt = load_mnist()
    net = BPC(a.alpha_gen, a.alpha_disc, a.lr_x, a.lr, a.wd, a.seed)
    rng = np.random.default_rng(a.seed)
    onehot = np.eye(10, dtype=np.float32)
    means = np.stack([X[y == c].mean(0) for c in range(10)])
    for ep in range(a.epochs):
        t0, order = perf_counter(), rng.permutation(len(X))
        for b in range(len(X) // a.batch):
            idx = order[b * a.batch:(b + 1) * a.batch]
            net.train_batch(X[idx], onehot[y[idx]], a.T)
        msg = f"epoch {ep + 1}/{a.epochs}: {perf_counter() - t0:6.1f}s"
        if a.alpha_disc > 0 or a.alpha_gen > 0:
            acc = (net.classify(Xt[:2000], a.T_eval).argmax(1) == yt[:2000]).mean() * 100
            msg += f"   test acc (first 2000) {acc:6.2f}%"
        print(msg, flush=True)
    acc = np.mean(np.concatenate([net.classify(Xt[i:i + 1000], a.T_eval).argmax(1) == yt[i:i + 1000] for i in range(0, len(Xt), 1000)])) * 100
    gen = net.generate(onehot, a.T_eval)
    rmse = np.sqrt(((gen - means) ** 2).mean(1)).mean()
    print(f"alpha_gen {a.alpha_gen} alpha_disc {a.alpha_disc}: test accuracy {acc:.2f}%   class-mean RMSE {rmse:.4f}")


if __name__ == "__main__":
    main()
