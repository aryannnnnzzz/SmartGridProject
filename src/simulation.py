import numpy as np
import pandas as pd


FAULT_RANGES = {
    "voltage_sag": ("voltage_pu", 0.7, 0.85),
    "frequency_deviation": ("frequency_hz", 49.0, 49.5),
    "line_overload": ("active_power_pu", 1.3, 1.5),
}


class GridSimulator:
    """Generate synthetic smart grid telemetry."""

    def __init__(self, timesteps=10_000, seed=42):
        self.timesteps = timesteps
        self.seed = seed
        self._data = self._generate_normal_data()

    def _generate_normal_data(self):
        rng = np.random.default_rng(self.seed)
        time = np.arange(self.timesteps)

        voltage_wave = 0.025 * np.sin(2 * np.pi * time / 500)
        voltage_noise = rng.normal(0.0, 0.005, self.timesteps)
        voltage = np.clip(1.0 + voltage_wave + voltage_noise, 0.95, 1.05)

        frequency_wave = 0.08 * np.sin(2 * np.pi * time / 1_000)
        frequency_noise = rng.normal(0.0, 0.03, self.timesteps)
        frequency = np.clip(50.0 + frequency_wave + frequency_noise, 49.8, 50.2)

        active_power_wave = 0.06 * np.sin(2 * np.pi * time / 750)
        active_power_noise = rng.normal(0.0, 0.02, self.timesteps)
        active_power = np.clip(0.2 + active_power_wave + active_power_noise, 0.1, 0.3)

        return pd.DataFrame(
            {
                "timestep": time,
                "voltage_pu": voltage,
                "frequency_hz": frequency,
                "active_power_pu": active_power,
                "is_anomaly": 0,
            }
        )

    def inject_fault(self, fault_type, window_start, window_end):
        if fault_type not in FAULT_RANGES:
            valid_faults = ", ".join(FAULT_RANGES)
            raise ValueError(f"fault_type must be one of: {valid_faults}")

        if not 0 <= window_start < window_end <= self.timesteps:
            raise ValueError("Fault window must satisfy 0 <= start < end <= timesteps.")

        rng = np.random.default_rng(self.seed + window_start + window_end)
        column_name, low, high = FAULT_RANGES[fault_type]
        window_size = window_end - window_start

        self._data.loc[window_start : window_end - 1, column_name] = rng.uniform(
            low, high, window_size
        )
        self._data.loc[window_start : window_end - 1, "is_anomaly"] = 1

    def get_data(self):
        return self._data.copy()


if __name__ == "__main__":
    simulator = GridSimulator()
    fault_rng = np.random.default_rng(simulator.seed)
    fault_types = ["voltage_sag", "frequency_deviation", "line_overload"]
    fault_window_size = 250
    used_windows = []

    for fault_type in fault_types:
        while True:
            window_start = int(
                fault_rng.integers(0, simulator.timesteps - fault_window_size)
            )
            window_end = window_start + fault_window_size

            overlaps_existing = any(
                window_start < used_end and window_end > used_start
                for used_start, used_end in used_windows
            )
            if not overlaps_existing:
                used_windows.append((window_start, window_end))
                break

        simulator.inject_fault(fault_type, window_start, window_end)

    data = simulator.get_data()
    data.to_csv("data/grid_data_with_faults.csv", index=False)
    print(data.head())
    print("Saved dataset to data/grid_data_with_faults.csv")
