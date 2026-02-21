"""
T4 — Build UE Weights

Inputs:
    Q: float32[N_UE]           - queue lengths
    R: float32[N_UE]           - achievable rates
    slice: int8[N_UE]          - slice assignments
    features: float32[N_UE, K] - UE feature vectors

Outputs:
    W: float32[N_UE]           - scheduling weights per UE
    slice_norm: float32[N_SLICE] - normalization factors per slice

Compute Requirements:
    - Nonlinear utility scoring
    - Slice-wise normalization
    - Multiple UE passes
"""

import numpy as np

from task_base import GlobalConfig, Task


class T4BuildUEWeights(Task):
    """Compute scheduling weights for each UE based on utility functions."""

    def __init__(self, config: dict = None, global_config: GlobalConfig = None):
        super().__init__(config or {}, global_config)
        self.alpha = config.get("alpha", 1.0) if config else 1.0  # Fairness parameter
        self.beta = config.get("beta", 0.5) if config else 0.5    # Rate weight

    def _deserialize(self, inputs: dict) -> dict:
        """Deserialize input bytes to numpy arrays."""
        data = self.deserialize_dict(inputs["data"])
        return {
            "Q": data["Q"],
            "R": data["R"],
            "slice": data["slice"],
            "features": data["features"],
        }

    def _compute(self, data: dict) -> dict:
        """
        Compute UE scheduling weights with utility-based scoring.

        Performs:
        - Proportional fair utility calculation
        - Feature-enhanced weight adjustment
        - Slice-wise normalization
        - Multiple refinement passes
        """
        N_UE = self.N_UE
        N_SLICE = self.N_SLICE
        K = self.K

        Q = data["Q"]
        R = data["R"]
        slice_arr = data["slice"]
        features = data["features"]

        # Initialize weights
        W = np.zeros(N_UE, dtype=np.float64)

        # Track historical throughput (simulated with features)
        # Use features to simulate past throughput averages
        T_avg = np.abs(np.dot(features, np.random.randn(K))) + 1e-8
        T_avg = T_avg / np.max(T_avg)  # Normalize to [0, 1]

        # Pass 1: Basic proportional fair utility
        # U(R) = R / T_avg^alpha (proportional fair)
        for ue in range(N_UE):
            if T_avg[ue] > 1e-8:
                pf_utility = R[ue] / (T_avg[ue] ** self.alpha)
            else:
                pf_utility = R[ue] * 1e6
            W[ue] = pf_utility

        # Pass 2: Queue-aware adjustment
        # Higher weight for UEs with longer queues
        Q_normalized = Q / (np.max(Q) + 1e-8)
        for ue in range(N_UE):
            queue_factor = 1.0 + np.log1p(Q_normalized[ue] * 10)
            W[ue] *= queue_factor

        # Pass 3: Rate-weighted adjustment
        # Balance between high rate and fairness
        R_normalized = R / (np.max(R) + 1e-8)
        for ue in range(N_UE):
            rate_factor = (1 - self.beta) + self.beta * R_normalized[ue]
            W[ue] *= rate_factor

        # Pass 4: Feature-based priority adjustment
        # Use features to compute priority scores
        # Generate feature weights dynamically based on K
        base_weights = np.array([
            1.0, 0.8, 0.6, 0.9, 0.7,  # First 5 features
            0.5, 0.4, 0.3, 0.6, 0.5,  # Next 5 features
            0.4, 0.3                   # Last 2 features
        ], dtype=np.float64)
        if K <= len(base_weights):
            feature_weights = base_weights[:K]
        else:
            # Extend with decreasing weights
            feature_weights = np.concatenate([
                base_weights,
                np.linspace(0.3, 0.1, K - len(base_weights))
            ])

        for ue in range(N_UE):
            priority_score = np.dot(features[ue, :], feature_weights)
            priority_factor = 1.0 + 0.2 * np.tanh(priority_score)
            W[ue] *= priority_factor

        # Pass 5: Nonlinear utility transformation
        # Apply sigmoid-like transformation for bounded weights
        for ue in range(N_UE):
            W[ue] = W[ue] / (1 + np.exp(-0.1 * (W[ue] - np.mean(W))))

        # Slice-wise normalization
        slice_norm = np.zeros(N_SLICE, dtype=np.float64)
        slice_sum = np.zeros(N_SLICE, dtype=np.float64)
        slice_count = np.zeros(N_SLICE, dtype=np.int32)

        for ue in range(N_UE):
            s = slice_arr[ue]
            slice_sum[s] += W[ue]
            slice_count[s] += 1

        for s in range(N_SLICE):
            if slice_count[s] > 0:
                slice_norm[s] = slice_sum[s] / slice_count[s]
            else:
                slice_norm[s] = 1.0

        # Normalize weights within each slice
        for ue in range(N_UE):
            s = slice_arr[ue]
            if slice_norm[s] > 1e-8:
                W[ue] = W[ue] / slice_norm[s]

        # Pass 6: Final smoothing and bounding
        W_mean = np.mean(W)
        W_std = np.std(W) + 1e-8

        for ue in range(N_UE):
            # Z-score normalization
            W[ue] = (W[ue] - W_mean) / W_std
            # Sigmoid transform to [0, 1]
            W[ue] = 1.0 / (1.0 + np.exp(-W[ue]))

        # Pass 7: Ensure minimum weight
        min_weight = 0.01
        for ue in range(N_UE):
            W[ue] = max(min_weight, W[ue])

        # Recompute slice norms after final normalization
        slice_norm = np.zeros(N_SLICE, dtype=np.float64)
        for s in range(N_SLICE):
            mask = slice_arr == s
            if np.any(mask):
                slice_norm[s] = np.mean(W[mask])
            else:
                slice_norm[s] = 1.0

        return {
            "W": W.astype(np.float32),
            "slice_norm": slice_norm.astype(np.float32),
        }

    def _serialize(self, outputs: dict) -> bytes:
        """Serialize outputs to bytes."""
        return self.serialize_dict(outputs)


if __name__ == "__main__":
    np.random.seed(0)

    print("=== T4 Build UE Weights Test Harness ===\n")

    cfg = GlobalConfig.get_global()

    # Generate synthetic inputs
    Q = np.random.exponential(scale=1.0, size=cfg.N_UE).astype(np.float32)
    R = np.random.uniform(0.1, 6.0, size=cfg.N_UE).astype(np.float32)
    slice_arr = np.random.randint(0, cfg.N_SLICE, size=cfg.N_UE, dtype=np.int8)
    features = np.random.randn(cfg.N_UE, cfg.K).astype(np.float32)

    input_data = {
        "Q": Q,
        "R": R,
        "slice": slice_arr,
        "features": features,
    }

    inputs = {"data": Task.serialize_dict(input_data)}

    task = T4BuildUEWeights()
    result = task.run(inputs)

    print("Metrics:")
    for key, value in result["metrics"].items():
        print(f"  {key}: {value}")

    outputs = Task.deserialize_dict(result["outputs"])
    print("\nOutputs:")
    for key, value in outputs.items():
        if len(value.shape) == 1 and value.shape[0] <= 10:
            print(f"  {key}: {value}")
        else:
            print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
            print(f"       min={value.min():.4f}, max={value.max():.4f}, mean={value.mean():.4f}")

    # Validate output shapes and dtypes
    assert outputs["W"].shape == (cfg.N_UE,)
    assert outputs["W"].dtype == np.float32
    assert outputs["slice_norm"].shape == (cfg.N_SLICE,)
    assert outputs["slice_norm"].dtype == np.float32

    # Validate weight bounds
    assert np.all(outputs["W"] >= 0.01), "Some weights below minimum"
    assert np.all(outputs["W"] <= 1.0), "Some weights above maximum"

    print("\n=== All assertions passed ===")
