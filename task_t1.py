"""
T1 — Traffic Predict

Inputs:
    Q: float32[N_UE]           - queue lengths
    cell: int16[N_UE]          - cell assignments
    slice: int8[N_UE]          - slice assignments
    features: float32[N_UE, K] - UE feature vectors

Outputs:
    D: float32[N_CELL, N_SLICE, TIME_HORIZON] - demand predictions
    variance: float32[N_CELL, N_SLICE]        - prediction variance

Compute Requirements:
    - Aggregate queues per (cell, slice)
    - Time-series prediction per slice
    - Monte-Carlo noise injection
"""

import numpy as np

from task_base import GlobalConfig, Task


class T1TrafficPredict(Task):
    """Predict traffic demand across cells and slices over time horizon."""

    def __init__(self, config: dict = None, global_config: GlobalConfig = None):
        super().__init__(config or {}, global_config)
        self.n_monte_carlo = config.get("n_monte_carlo", 100) if config else 100

    def _deserialize(self, inputs: dict) -> dict:
        """Deserialize input bytes to numpy arrays."""
        data = self.deserialize_dict(inputs["data"])
        return {
            "Q": data["Q"],
            "cell": data["cell"],
            "slice": data["slice"],
            "features": data["features"],
        }

    def _compute(self, data: dict) -> dict:
        """
        Predict traffic demand with time-series forecasting.

        Performs:
        - Queue aggregation per (cell, slice)
        - Time-series prediction with AR model
        - Monte-Carlo variance estimation
        """
        N_UE = self.N_UE
        N_CELL = self.N_CELL
        N_SLICE = self.N_SLICE
        TIME_HORIZON = self.TIME_HORIZON

        Q = data["Q"]
        cell = data["cell"]
        slice_arr = data["slice"]
        features = data["features"]

        # Aggregate queues per (cell, slice)
        aggregated = np.zeros((N_CELL, N_SLICE), dtype=np.float64)
        counts = np.zeros((N_CELL, N_SLICE), dtype=np.int32)

        for ue in range(N_UE):
            c = cell[ue]
            s = slice_arr[ue]
            aggregated[c, s] += Q[ue]
            counts[c, s] += 1

        # Avoid division by zero
        counts = np.maximum(counts, 1)
        mean_queue = (aggregated / counts).astype(np.float32)

        # Time-series prediction (AR-style model)
        D = np.zeros((N_CELL, N_SLICE, TIME_HORIZON), dtype=np.float32)

        # Compute feature-based coefficients per (cell, slice)
        for c in range(N_CELL):
            for s in range(N_SLICE):
                # Get UEs in this cell-slice
                mask = (cell == c) & (slice_arr == s)
                if not np.any(mask):
                    continue

                ue_features = features[mask]
                ue_queues = Q[mask]

                # Compute AR coefficients from features
                # Non-trivial: weighted combination of features
                weights = np.mean(ue_features, axis=0)
                weights = weights / (np.linalg.norm(weights) + 1e-8)

                # Base demand from current queue
                base_demand = np.mean(ue_queues)

                # Time-series prediction with decay and seasonality
                for t in range(TIME_HORIZON):
                    decay = np.exp(-0.1 * t)
                    seasonal = 1.0 + 0.2 * np.sin(2 * np.pi * t / TIME_HORIZON)
                    trend = 1.0 + 0.05 * t

                    # Feature-weighted prediction
                    feature_effect = np.dot(weights, np.mean(ue_features, axis=0))
                    feature_effect = np.tanh(feature_effect)

                    D[c, s, t] = base_demand * decay * seasonal * trend * (1 + feature_effect)

        # Monte-Carlo variance estimation
        variance = np.zeros((N_CELL, N_SLICE), dtype=np.float32)

        for c in range(N_CELL):
            for s in range(N_SLICE):
                mask = (cell == c) & (slice_arr == s)
                if not np.any(mask):
                    continue

                ue_queues = Q[mask]
                base_demand = np.mean(ue_queues)

                # Monte-Carlo samples
                samples = np.zeros(self.n_monte_carlo, dtype=np.float32)
                for mc in range(self.n_monte_carlo):
                    noise = np.random.normal(0, 0.1, size=len(ue_queues))
                    perturbed = ue_queues * (1 + noise)
                    samples[mc] = np.mean(perturbed)

                variance[c, s] = np.var(samples)

        # Additional smoothing passes
        for _ in range(3):
            D_smoothed = np.zeros_like(D)
            for t in range(TIME_HORIZON):
                if t == 0:
                    D_smoothed[:, :, t] = D[:, :, t]
                elif t == TIME_HORIZON - 1:
                    D_smoothed[:, :, t] = D[:, :, t]
                else:
                    D_smoothed[:, :, t] = 0.25 * D[:, :, t-1] + 0.5 * D[:, :, t] + 0.25 * D[:, :, t+1]
            D = D_smoothed

        return {
            "D": D.astype(np.float32),
            "variance": variance.astype(np.float32),
        }

    def _serialize(self, outputs: dict) -> bytes:
        """Serialize outputs to bytes."""
        return self.serialize_dict(outputs)


if __name__ == "__main__":
    np.random.seed(0)

    print("=== T1 Traffic Predict Test Harness ===\n")

    cfg = GlobalConfig.get_global()

    # Generate synthetic inputs matching T0 outputs
    Q = np.random.exponential(scale=1.0, size=cfg.N_UE).astype(np.float32)
    cell = np.random.randint(0, cfg.N_CELL, size=cfg.N_UE, dtype=np.int16)
    slice_arr = np.random.randint(0, cfg.N_SLICE, size=cfg.N_UE, dtype=np.int8)
    features = np.random.randn(cfg.N_UE, cfg.K).astype(np.float32)

    input_data = {
        "Q": Q,
        "cell": cell,
        "slice": slice_arr,
        "features": features,
    }

    inputs = {"data": Task.serialize_dict(input_data)}

    task = T1TrafficPredict()
    result = task.run(inputs)

    print("Metrics:")
    for key, value in result["metrics"].items():
        print(f"  {key}: {value}")

    outputs = Task.deserialize_dict(result["outputs"])
    print("\nOutputs:")
    for key, value in outputs.items():
        print(f"  {key}: shape={value.shape}, dtype={value.dtype}")

    # Validate output shapes and dtypes
    assert outputs["D"].shape == (cfg.N_CELL, cfg.N_SLICE, cfg.TIME_HORIZON)
    assert outputs["D"].dtype == np.float32
    assert outputs["variance"].shape == (cfg.N_CELL, cfg.N_SLICE)
    assert outputs["variance"].dtype == np.float32

    print("\n=== All assertions passed ===")
