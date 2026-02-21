"""
T0 — Collect State

Inputs: none (synthetic generation)

Outputs:
    Q: float32[N_UE]           - queue lengths
    CQI: int8[N_UE]            - channel quality indicators
    SINR: float32[N_UE]        - signal-to-interference-plus-noise ratio
    cell: int16[N_UE]          - cell assignments
    slice: int8[N_UE]          - slice assignments
    features: float32[N_UE, K] - UE feature vectors

Compute Requirements:
    - Queue normalization (log scale)
    - CQI → SINR mapping
    - Feature expansion
    - Multiple full-array passes
"""

import numpy as np

from task_base import GlobalConfig, Task


class T0CollectState(Task):
    """Collect and synthesize UE state for the scheduling pipeline."""

    def __init__(self, config: dict = None, global_config: GlobalConfig = None):
        super().__init__(config or {}, global_config)

    def _deserialize(self, inputs: dict) -> dict:
        """T0 has no inputs - returns empty dict."""
        return {}

    def _compute(self, data: dict) -> dict:
        """
        Synthesize UE state with non-trivial computation.

        Performs:
        - Queue generation with log normalization
        - CQI generation and mapping to SINR
        - Cell and slice assignment
        - Feature expansion with multiple passes
        """
        N_UE = self.N_UE
        N_CELL = self.N_CELL
        N_SLICE = self.N_SLICE
        K = self.K

        # Generate raw queue lengths (exponential distribution)
        raw_Q = np.random.exponential(scale=1000.0, size=N_UE).astype(np.float32)

        # Queue normalization (log scale) - multiple passes
        Q = np.log1p(raw_Q)
        for _ in range(5):  # Multiple normalization passes
            Q = Q / (np.max(Q) + 1e-8)
            Q = np.log1p(Q * 1000.0)
        Q = Q.astype(np.float32)

        # Generate CQI (0-15 scale)
        CQI = np.random.randint(0, 16, size=N_UE, dtype=np.int8)

        # CQI → SINR mapping (non-linear)
        # SINR = f(CQI) with realistic mapping curve
        cqi_to_sinr_base = np.array(
            [-6.7, -4.7, -2.3, 0.2, 2.4, 4.3, 5.9, 8.1,
             10.3, 11.7, 14.1, 16.3, 18.7, 21.0, 22.7, 24.0],
            dtype=np.float32
        )
        SINR = cqi_to_sinr_base[CQI]

        # Add fading/noise to SINR
        fading = np.random.normal(0, 2.0, size=N_UE).astype(np.float32)
        SINR = SINR + fading

        # Non-linear adjustments (multiple passes)
        for _ in range(3):
            SINR = SINR + 0.1 * np.sin(SINR * 0.5)
            SINR = np.clip(SINR, -10.0, 30.0)
        SINR = SINR.astype(np.float32)

        # Cell assignment (weighted random based on synthetic location)
        cell_probs = np.random.dirichlet(np.ones(N_CELL), size=N_UE)
        cell = np.argmax(cell_probs, axis=1).astype(np.int16)

        # Slice assignment (based on traffic type simulation)
        # Dynamically generate slice weights based on N_SLICE
        if N_SLICE <= 5:
            slice_weights = np.array([0.3, 0.25, 0.2, 0.15, 0.1])[:N_SLICE]
        else:
            slice_weights = np.ones(N_SLICE) / N_SLICE
        slice_weights = slice_weights / slice_weights.sum()  # Normalize
        slice_cumsum = np.cumsum(slice_weights)
        slice_rand = np.random.random(N_UE)
        slice_arr = np.searchsorted(slice_cumsum, slice_rand).astype(np.int8)

        # Feature expansion (K-dimensional features per UE)
        features = np.zeros((N_UE, K), dtype=np.float32)

        # Base features from existing data (up to K features)
        if K >= 1:
            features[:, 0] = Q / (np.max(Q) + 1e-8)
        if K >= 2:
            features[:, 1] = CQI.astype(np.float32) / 15.0
        if K >= 3:
            features[:, 2] = (SINR + 10.0) / 40.0
        if K >= 4:
            features[:, 3] = cell.astype(np.float32) / max(N_CELL, 1)
        if K >= 5:
            features[:, 4] = slice_arr.astype(np.float32) / max(N_SLICE, 1)

        # Derived features with non-trivial computation
        if K >= 6:
            features[:, 5] = np.exp(-Q / (np.mean(Q) + 1e-8))
        if K >= 7:
            features[:, 6] = np.tanh(SINR / 10.0)
        if K >= 8:
            features[:, 7] = np.sin(features[:, 0] * np.pi)
        if K >= 9:
            features[:, 8] = np.cos(features[:, 1] * np.pi)

        # Cross-features
        if K >= 10:
            features[:, 9] = features[:, 0] * features[:, 1]
        if K >= 11:
            features[:, 10] = features[:, 2] * features[:, 3]
        if K >= 12:
            features[:, 11] = np.sqrt(features[:, 0]**2 + features[:, 1]**2 + 1e-8)

        # Multiple normalization passes over all features
        for _ in range(3):
            mean = np.mean(features, axis=0, keepdims=True)
            std = np.std(features, axis=0, keepdims=True) + 1e-8
            features = (features - mean) / std
            features = np.tanh(features)

        features = features.astype(np.float32)

        return {
            "Q": Q,
            "CQI": CQI,
            "SINR": SINR,
            "cell": cell,
            "slice": slice_arr,
            "features": features,
        }

    def _serialize(self, outputs: dict) -> bytes:
        """Serialize all outputs to bytes."""
        return self.serialize_dict(outputs)


if __name__ == "__main__":
    np.random.seed(0)

    print("=== T0 Collect State Test Harness ===\n")

    # Test with default config
    cfg = GlobalConfig.get_global()
    task = T0CollectState()
    result = task.run({})

    print("Metrics:")
    for key, value in result["metrics"].items():
        print(f"  {key}: {value}")

    outputs = Task.deserialize_dict(result["outputs"])
    print("\nOutputs:")
    for key, value in outputs.items():
        print(f"  {key}: shape={value.shape}, dtype={value.dtype}")

    # Validate output shapes and dtypes
    assert outputs["Q"].shape == (cfg.N_UE,) and outputs["Q"].dtype == np.float32
    assert outputs["CQI"].shape == (cfg.N_UE,) and outputs["CQI"].dtype == np.int8
    assert outputs["SINR"].shape == (cfg.N_UE,) and outputs["SINR"].dtype == np.float32
    assert outputs["cell"].shape == (cfg.N_UE,) and outputs["cell"].dtype == np.int16
    assert outputs["slice"].shape == (cfg.N_UE,) and outputs["slice"].dtype == np.int8
    assert outputs["features"].shape == (cfg.N_UE, cfg.K) and outputs["features"].dtype == np.float32

    # Test with custom config
    print("\n=== Testing with custom config ===")
    custom_cfg = GlobalConfig(n_ue=1000, n_cell=3, n_slice=3, k=6)
    task2 = T0CollectState(global_config=custom_cfg)
    result2 = task2.run({})
    outputs2 = Task.deserialize_dict(result2["outputs"])
    print(f"  Custom config: N_UE={custom_cfg.N_UE}, N_CELL={custom_cfg.N_CELL}")
    print(f"  Q shape: {outputs2['Q'].shape}")
    print(f"  features shape: {outputs2['features'].shape}")

    print("\n=== All assertions passed ===")
