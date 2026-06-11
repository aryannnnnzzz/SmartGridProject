import numpy as np
import pandas as pd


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
            }
        )

    def get_data(self):
        return self._data.copy()


if __name__ == "__main__":
    simulator = GridSimulator()
    data = simulator.get_data()
    print(data.head())
