import csv
import os
import gzip
import struct
import numpy as np
import matplotlib.pyplot as plt


# --- Data loading (numpy version) ---

def load_csv_numpy(path):
    with open(path, "r", newline="") as file:
        reader = csv.reader(file)
        header = next(reader)
        rows = [[float(v) for v in r] for r in reader if r]
    data = np.array(rows)
    X = data[:, :-1]              # (N, num_features)
    y = data[:, -1].reshape(-1, 1)  # (N, 1) — keep as column vector, not flat array
    feature_names = header[:-1]
    label_name = header[-1]
    return X, y, feature_names, label_name

def load_idx_numpy(images_path, labels_path, positive_class=6):
    """
    Reads Fashion-MNIST's raw .gz IDX files straight into the same
    (X, y, feature_names, label_name) shape that load_csv_numpy returns,
    so relu_network_numpy() doesn't need to care which loader was used.

    images_path / labels_path: paths to the *-images-idx3-ubyte.gz and
        *-labels-idx1-ubyte.gz files (e.g. t10k-images.gz / t10k-labels.gz).
    positive_class: the original Fashion-MNIST label to treat as class 1
        (default 6 = "Shirt"). Everything else becomes class 0.
    """
    with gzip.open(images_path, 'rb') as f:
        magic, num, rows, cols = struct.unpack('>IIII', f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows * cols)

    with gzip.open(labels_path, 'rb') as f:
        magic, num = struct.unpack('>II', f.read(8))
        raw_labels = np.frombuffer(f.read(), dtype=np.uint8)

    X = images.astype(float) / 255.0                       # normalize 0-1, same as the CSV version
    y = (raw_labels == positive_class).astype(float).reshape(-1, 1)  # binary relabel, same as the CSV version

    feature_names = [f"pixel{i}" for i in range(X.shape[1])]
    label_name = "label"
    return X, y, feature_names, label_name

def train_test_split_numpy(X, y, test_ratio, seed_value):
    n = X.shape[0]
    rng = np.random.RandomState(seed_value)
    index = rng.permutation(n)
    cut = int(n * (1 - test_ratio))
    train_idx, test_idx = index[:cut], index[cut:]
    return X[train_idx], y[train_idx], X[test_idx], y[test_idx]


# --- Activations (vectorized — operate on whole arrays at once, no per-element loop) ---

def relu(Z):
    return np.maximum(0.0, Z)

def relu_derivative(Z):
    return (Z > 0).astype(float)

def sigmoid(Z):
    return 1 / (1 + np.exp(-Z))


# --- Parameter setup ---

def set_up_layer_weights_numpy(num_features_in, num_neurons, seed_value=75):
    # small random init instead of all-zeros: with matrix ops, all-zero weights
    # make every hidden neuron compute the identical gradient and update identically,
    # so they'd never differentiate from each other. This wasn't an issue in the
    # single-neuron loop version since there was only ever one neuron to begin with.
    rng = np.random.RandomState(seed_value)
    W = rng.randn(num_features_in, num_neurons) * 0.01
    b = np.zeros((1, num_neurons))
    return W, b

def set_up_output_weights_numpy(num_neurons_in, seed_value=76):
    rng = np.random.RandomState(seed_value)
    W = rng.randn(num_neurons_in, 1) * 0.01
    b = np.zeros((1, 1))
    return W, b


# --- Forward / backward, fully vectorized across the whole batch at once ---

def forward_pass(X, W1, b1, W2, b2):
    Z1 = X @ W1 + b1        # (N, num_hidden)
    A1 = relu(Z1)
    Z2 = A1 @ W2 + b2       # (N, 1)
    A2 = sigmoid(Z2)
    return Z1, A1, Z2, A2

def backward_pass(X, y, Z1, A1, W2, A2, learning_rate, W1, b1, b2):
    n = X.shape[0]

    # output layer (sigmoid + BCE still cancels to A2 - y, same as the loop version)
    dZ2 = A2 - y                          # (N, 1)
    dW2 = (A1.T @ dZ2) / n                # (num_hidden, 1)
    db2 = np.sum(dZ2, axis=0, keepdims=True) / n

    # hidden layer (chain rule through ReLU, whole layer at once)
    dA1 = dZ2 @ W2.T                      # (N, num_hidden)
    dZ1 = dA1 * relu_derivative(Z1)       # elementwise gate — dead neurons get zero gradient
    dW1 = (X.T @ dZ1) / n                 # (num_features, num_hidden)
    db1 = np.sum(dZ1, axis=0, keepdims=True) / n

    W1 = W1 - learning_rate * dW1
    b1 = b1 - learning_rate * db1
    W2 = W2 - learning_rate * dW2
    b2 = b2 - learning_rate * db2
    return W1, b1, W2, b2


# --- Loss ---

def bce_loss(A2, y):
    eps = 1e-12
    losses = -(y * np.log(A2 + eps) + (1 - y) * np.log(1 - A2 + eps))
    return float(np.mean(losses))


# --- Training loop (mirrors relu_network() from relu_network.py, batch gradient descent) ---

def relu_network_numpy(X, y, run_name, learning_rate, epochs, num_hidden_neurons=6):
    folder_name = run_name + "_relu_numpy"
    os.makedirs(folder_name, exist_ok=True)
    X_train, y_train, X_test, y_test = train_test_split_numpy(X, y, test_ratio=0.3, seed_value=75)

    num_features = X_train.shape[1]
    W1, b1 = set_up_layer_weights_numpy(num_features, num_hidden_neurons)
    W2, b2 = set_up_output_weights_numpy(num_hidden_neurons)

    loss_history = []
    for epoch in range(epochs):
        Z1, A1, Z2, A2 = forward_pass(X_train, W1, b1, W2, b2)
        W1, b1, W2, b2 = backward_pass(X_train, y_train, Z1, A1, W2, A2, learning_rate, W1, b1, b2)
        loss_history.append(bce_loss(A2, y_train))

    plot_loss_over_epochs(loss_history, folder_name)
    test_accuracy = evaluate(X_test, y_test, W1, b1, W2, b2)
    print(f"Test accuracy: {test_accuracy:.3f}")

    return W1, b1, W2, b2


def evaluate(X, y, W1, b1, W2, b2):
    _, _, _, A2 = forward_pass(X, W1, b1, W2, b2)
    predictions = (A2 >= 0.5).astype(int)
    return float(np.mean(predictions == y))


def plot_loss_over_epochs(loss_history, output_folder):
    epochs = range(1, len(loss_history) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, loss_history, label="BCE Loss")
    plt.xlabel("Epoch")
    plt.ylabel("BCE Loss")
    plt.title("Loss Over Epochs (numpy, ReLU hidden layer + sigmoid output)")
    plt.legend()
    plt.savefig(os.path.join(output_folder, 'loss.png'))
    plt.close()
    print("Saved loss.png — open it in the file explorer to view.")


if __name__ == "__main__":
    # --- Option A: small CSV sample, good for comprehension / quick runs ---
    # X, y, feature_names, label_name = load_csv_numpy("shirt_vs_not_shirt_sample.csv")
    # relu_network_numpy(X, y, run_name="csv_sample", learning_rate=0.1, epochs=1000, num_hidden_neurons=6)

    # --- Option B: full IDX dataset, straight from the .gz files, no CSV middleman ---
    X, y, feature_names, label_name = load_idx_numpy(
        "t10k-images.gz", "t10k-labels.gz", positive_class=6
    )
    relu_network_numpy(X, y, run_name="idx_full", learning_rate=0.1, epochs=1000, num_hidden_neurons=6)
