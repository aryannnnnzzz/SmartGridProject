import matplotlib.pyplot as plt


PLOT_COLUMNS = [
    ("voltage_pu", "Voltage (pu)"),
    ("frequency_hz", "Frequency (Hz)"),
    ("active_power_pu", "Active Power (pu)"),
]


def _add_anomaly_spans(axis, timesteps, anomaly_mask, color, alpha, label):
    in_region = False
    region_start = None
    label_added = False

    for index, is_anomaly in enumerate(anomaly_mask):
        if is_anomaly and not in_region:
            in_region = True
            region_start = timesteps[index]
        elif not is_anomaly and in_region:
            axis.axvspan(
                region_start,
                timesteps[index - 1],
                color=color,
                alpha=alpha,
                label=label if not label_added else None,
            )
            label_added = True
            in_region = False

    if in_region:
        axis.axvspan(
            region_start,
            timesteps[-1],
            color=color,
            alpha=alpha,
            label=label if not label_added else None,
        )


def plot_anomaly_results(df, predictions):
    timesteps = df["timestep"].to_numpy()
    actual_anomalies = df["is_anomaly"].to_numpy() == 1
    predicted_anomalies = predictions == 1

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)

    for axis, (column_name, label) in zip(axes, PLOT_COLUMNS):
        axis.plot(timesteps, df[column_name], linewidth=1.0, label=label)
        _add_anomaly_spans(
            axis,
            timesteps,
            actual_anomalies,
            color="red",
            alpha=0.15,
            label="Ground-truth anomaly",
        )
        axis.scatter(
            timesteps[predicted_anomalies],
            df.loc[predicted_anomalies, column_name],
            color="darkorange",
            marker="x",
            s=20,
            label="Predicted anomaly",
        )
        axis.set_ylabel(label)
        axis.legend(loc="upper right")
        axis.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Timestep")
    fig.suptitle("Smart Grid Anomaly Detection Results")
    fig.tight_layout()
    return fig
