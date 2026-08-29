import csv
import random
import os
import matplotlib.pyplot as plt
import numpy as np


# --- Data loading / splitting (same as sigmoid.py) ---

def load_csv(path):
    with open(path, "r", newline="") as file:
        file_reader = csv.reader(file)
        header = next(file_reader)
        rows = []
        for r in file_reader:
            if not r:
                continue
            row = []
            for value in r:
                number_value = float(value)
                row.append(number_value)
            rows.append(row)
    feature_data = []
    for r in rows:
        feature_data.append(r[:-1])
    label_data = []
    for r in rows:
        value = int(r[-1])
        label_data.append(value)
    feature_name = header[:-1]
    label_name = header[-1]
    return feature_data, label_data, feature_name, label_name

def get_data_list(data, indexes):
    lst = []
    for i in indexes:
        lst.append(data[i])
    return lst

def train_test_split(features, labels, test_ratio, seed_value):
    index = []
    length = len(features)
    for i in range(length):
        index.append(i)
    seed = random.Random(seed_value)
    seed.shuffle(index)
    cut = int(length * (1 - test_ratio))
    train_index = index[:cut]
    test_index = index[cut:]
    features_train = get_data_list(features, train_index)
    labels_train = get_data_list(labels, train_index)
    features_test = get_data_list(features, test_index)
    labels_test = get_data_list(labels, test_index)
    return features_train, labels_train, features_test, labels_test


# --- Neuron-level building blocks ---

def dot_product_one_vector(features_row, weights, bias):
    total = 0
    for i in range(len(features_row)):
        total += weights[i] * features_row[i]
    total += bias
    return total

def set_up_weights(num_features):
    weights = []
    for value in range(num_features):
        weights.append(0.0)
    return weights

def activation_function(z):
    # sigmoid, same as sigmoid.py — used on the OUTPUT neuron only
    prediction = 1 / (1 + np.exp(-z))
    return prediction

def relu(z):
    return max(0.0, z)

def relu_derivative(z):
    return 1.0 if z > 0 else 0.0


# --- Layer-level building blocks ---

def set_up_layer_weights(num_neurons, num_features_in):
    layer_weights = []
    layer_biases = []
    for n in range(num_neurons):
        layer_weights.append(set_up_weights(num_features_in))
        layer_biases.append(0.0)
    return layer_weights, layer_biases

def forward_hidden_layer(features_row, layer_weights, layer_biases):
    z_values = []       # pre-activation, needed later for relu_derivative
    activations = []
    for n in range(len(layer_weights)):
        z = dot_product_one_vector(features_row, layer_weights[n], layer_biases[n])
        z_values.append(z)
        activations.append(relu(z))
    return z_values, activations

def forward_output_neuron(hidden_activations, output_weights, output_bias):
    z_out = dot_product_one_vector(hidden_activations, output_weights, output_bias)
    pred = activation_function(z_out)
    return z_out, pred

def backward_pass(features_row, true_label, z_hidden, hidden_activations,
                   output_weights, output_bias, pred,
                   layer_weights, layer_biases, learning_rate):

    # --- Output neuron gradient (sigmoid + BCE cancels cleanly to pred - true) ---
    d_output = pred - true_label

    new_output_weights = output_weights.copy()
    for i in range(len(output_weights)):
        new_output_weights[i] -= learning_rate * d_output * hidden_activations[i]
    new_output_bias = output_bias - learning_rate * d_output

    # --- Hidden neuron gradients (chain rule through ReLU) ---
    for n in range(len(layer_weights)):
        d_hidden_activation = d_output * output_weights[n]
        d_hidden_z = d_hidden_activation * relu_derivative(z_hidden[n])

        for j in range(len(features_row)):
            layer_weights[n][j] -= learning_rate * d_hidden_z * features_row[j]
        layer_biases[n] -= learning_rate * d_hidden_z

    return layer_weights, layer_biases, new_output_weights, new_output_bias


# --- Training loop (mirrors sigmoid() in sigmoid.py) ---

def relu_network(path, learning_rate, epochs, num_hidden_neurons=6, label="label"):
    x, y, feature_names, label_name = load_csv(path)
    folder_name = os.path.splitext(os.path.basename(path))[0] + "_relu"
    os.makedirs(folder_name, exist_ok=True)
    x_train, y_train, x_test, y_test = train_test_split(x, y, test_ratio=0.3, seed_value=75)

    num_features = len(x_train[0])
    layer_weights, layer_biases = set_up_layer_weights(num_hidden_neurons, num_features)
    output_weights = set_up_weights(num_hidden_neurons)
    output_bias = 0.0

    loss_history = []

    for epoch in range(epochs):
        for i in range(len(x_train)):
            features_row = x_train[i]
            true_label = y_train[i]

            z_hidden, hidden_activations = forward_hidden_layer(features_row, layer_weights, layer_biases)
            z_out, pred = forward_output_neuron(hidden_activations, output_weights, output_bias)

            layer_weights, layer_biases, output_weights, output_bias = backward_pass(
                features_row, true_label, z_hidden, hidden_activations,
                output_weights, output_bias, pred,
                layer_weights, layer_biases, learning_rate
            )

        # epoch-level BCE loss for tracking
        losses = []
        for k in range(len(x_train)):
            _, hidden_activations = forward_hidden_layer(x_train[k], layer_weights, layer_biases)
            _, pred = forward_output_neuron(hidden_activations, output_weights, output_bias)
            true_label = y_train[k]
            if true_label == 1:
                losses.append(-1 * np.log(max(pred, 1e-12)))
            else:
                losses.append(-1 * np.log(max(1 - pred, 1e-12)))
        loss_history.append(sum(losses) / len(losses))

    plot_loss_over_epochs(loss_history, folder_name)
    return layer_weights, layer_biases, output_weights, output_bias


def plot_loss_over_epochs(loss_history, output_folder):
    epochs = range(1, len(loss_history) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, loss_history, label="BCE Loss")
    plt.xlabel("Epoch")
    plt.ylabel("BCE Loss")
    plt.title("Loss Over Epochs (ReLU hidden layer + sigmoid output)")
    plt.legend()
    plt.savefig(os.path.join(output_folder, 'loss.png'))
    plt.close()
    print("Saved loss.png — open it in the file explorer to view.")


if __name__ == "__main__":
    # Update this path to your shirts-vs-not-shirts CSV once it's ready
    relu_network("dataset1.csv", learning_rate=0.01, epochs=1000, num_hidden_neurons=6, label="label")
