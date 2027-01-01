import numpy as np
import os
from deepity import GraphSimplePCN
from deepity.layer import Linear, Sigmoid

N_BATCHES = 20  # enough to exercise every activation type, both
                 # mu-cache branches (hit and miss), and the full
                 # settling loop repeatedly -- not aiming for
                 # convergence, just representative code-path coverage


def load_pgo_subset():
    import gzip
    import urllib.request

    print("PGO workload: fetching MNIST (cached after first run)...")
    base_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"
    files: dict[str, str] = {
        "x_train": "train-images-idx3-ubyte.gz",
        "y_train": "train-labels-idx1-ubyte.gz",
    }
    data_dir = "./data"
    os.makedirs(data_dir, exist_ok=True)
    paths: dict[str, str] = {}
    for key, fname in files.items():
        filepath = os.path.join(data_dir, fname)
        paths[key] = filepath
        if not os.path.exists(filepath):
            urllib.request.urlretrieve(base_url + fname, filepath)

    with gzip.open(paths["x_train"], 'rb') as f:
        X_raw = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784)
    with gzip.open(paths["y_train"], 'rb') as f:
        y_labels = np.frombuffer(f.read(), np.uint8, offset=8)

    # Only load enough for N_BATCHES -- no need for the full 60k images
    BATCH_SIZE = 250
    needed = BATCH_SIZE * N_BATCHES
    X = X_raw[:needed].astype(np.float32) / 255.0
    y = y_labels[:needed]

    eps = 0.001
    Y = np.full((y.shape[0], 10), eps, dtype=np.float32)
    Y[np.arange(y.shape[0]), y] = 1.0 - eps

    return X, Y, BATCH_SIZE


def main():
    X, Y, BATCH_SIZE = load_pgo_subset()

    # The architecture ends on a Linear with no activation, so the sigmoid
    # coverage goes on the two hidden layers.
    net = GraphSimplePCN(
        Linear(784, 512), Sigmoid(),
        Linear(512, 512), Sigmoid(),
        Linear(512, 10),
        batch_size=BATCH_SIZE,
    )
    net.configure(learning_rate=0.00373, inference_rate=0.08, optimizer="ADAM")

    print(f"PGO workload: running {N_BATCHES} batches, 30 steps each...")
    for b in range(N_BATCHES):
        X_batch = X[b * BATCH_SIZE:(b + 1) * BATCH_SIZE]
        Y_batch = Y[b * BATCH_SIZE:(b + 1) * BATCH_SIZE]
        net.train_step(X_batch, Y_batch, 30)

    print("PGO workload complete.")


if __name__ == "__main__":
    main()
