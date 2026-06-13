import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import StandardScaler

from visualization import plot_anomaly_results


DATA_PATH = "data/grid_data_with_faults.csv"
PLOT_PATH = "data/anomaly_plot.png"
FEATURE_COLUMNS = ["voltage_pu", "frequency_hz", "active_power_pu"]
TARGET_COLUMN = "is_anomaly"
WINDOW_SIZE = 50
LSTM_HIDDEN_SIZE = 32
LSTM_LATENT_SIZE = 8
LSTM_EPOCHS = 20
BATCH_SIZE = 64


def load_dataset(path=DATA_PATH):
    data = pd.read_csv(path)
    features = data[FEATURE_COLUMNS]
    target = data[TARGET_COLUMN]
    return data, features, target


def train_model(features):
    model = IsolationForest(
        n_estimators=100,
        contamination="auto",
        random_state=42,
    )
    model.fit(features)
    return model


def predict_anomalies(model, features):
    raw_predictions = model.predict(features)
    return (raw_predictions == -1).astype(int)


class LSTMAutoencoder(nn.Module):
    def __init__(self, input_size, hidden_size=LSTM_HIDDEN_SIZE, latent_size=LSTM_LATENT_SIZE):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.latent_size = latent_size

        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
        )
        self.hidden_to_latent = nn.Linear(hidden_size, latent_size)
        self.decoder = nn.LSTM(
            input_size=latent_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
        )
        self.output_layer = nn.Linear(hidden_size, input_size)

    def forward(self, inputs):
        sequence_length = inputs.size(1)

        # LSTM encoder math: each timestep updates gates i_t, f_t, o_t and
        # candidate g_t, then computes c_t = f_t * c_{t-1} + i_t * g_t and
        # h_t = o_t * tanh(c_t). The final hidden state summarizes the window.
        _, (hidden_state, _) = self.encoder(inputs)
        bottleneck = self.hidden_to_latent(hidden_state[-1])

        repeated_bottleneck = bottleneck.unsqueeze(1).repeat(1, sequence_length, 1)

        # LSTM decoder math: the latent vector is repeated across the sequence,
        # and the decoder applies the same gate equations to reconstruct each
        # original feature vector from the compressed representation.
        decoded_sequence, _ = self.decoder(repeated_bottleneck)
        reconstruction = self.output_layer(decoded_sequence)
        return reconstruction


def create_windows(features, labels=None, window_size=WINDOW_SIZE):
    windows = []
    window_labels = []

    for start_index in range(0, len(features) - window_size + 1):
        end_index = start_index + window_size
        windows.append(features[start_index:end_index])

        if labels is not None:
            window_labels.append(int(labels[start_index:end_index].max()))

    windows = np.asarray(windows, dtype=np.float32)
    if labels is None:
        return windows
    return windows, np.asarray(window_labels, dtype=np.int64)


def train_lstm_autoencoder(normal_windows, input_size):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMAutoencoder(input_size=input_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_function = nn.MSELoss()

    dataset = TensorDataset(torch.tensor(normal_windows, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model.train()
    for epoch in range(LSTM_EPOCHS):
        epoch_loss = 0.0

        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            reconstruction = model(batch)
            loss = loss_function(reconstruction, batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch.size(0)

        average_loss = epoch_loss / len(loader.dataset)
        print(f"LSTM epoch {epoch + 1}/{LSTM_EPOCHS} - loss: {average_loss:.6f}")

    return model


def compute_reconstruction_errors(model, windows):
    device = next(model.parameters()).device
    dataset = TensorDataset(torch.tensor(windows, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    errors = []

    model.eval()
    with torch.no_grad():
        for (batch,) in loader:
            batch = batch.to(device)
            reconstruction = model(batch)
            batch_errors = torch.mean((reconstruction - batch) ** 2, dim=(1, 2))
            errors.extend(batch_errors.cpu().numpy())

    return np.asarray(errors)


def evaluate_lstm_autoencoder(features, labels):
    scaler = StandardScaler()
    normal_features = features[labels == 0]
    scaler.fit(normal_features)

    scaled_features = scaler.transform(features)
    windows, window_labels = create_windows(scaled_features, labels.to_numpy())
    normal_windows = windows[window_labels == 0]

    model = train_lstm_autoencoder(
        normal_windows=normal_windows,
        input_size=len(FEATURE_COLUMNS),
    )
    reconstruction_errors = compute_reconstruction_errors(model, windows)
    threshold = np.percentile(reconstruction_errors, 95)
    lstm_predictions = (reconstruction_errors >= threshold).astype(int)
    final_f1 = f1_score(window_labels, lstm_predictions, zero_division=0)

    print(f"LSTM Autoencoder reconstruction threshold: {threshold:.6f}")
    print(f"LSTM Autoencoder F1-score: {final_f1:.4f}")


if __name__ == "__main__":
    df, X, y_true = load_dataset()
    isolation_forest = train_model(X)
    y_pred = predict_anomalies(isolation_forest, X)

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=["normal", "anomaly"],
            zero_division=0,
        )
    )

    figure = plot_anomaly_results(df, y_pred)
    figure.savefig(PLOT_PATH, dpi=150)
    print(f"Saved anomaly plot to {PLOT_PATH}")

    evaluate_lstm_autoencoder(X, y_true)
