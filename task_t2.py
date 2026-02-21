"""
T2 — Link Quality Map

Inputs:
    CQI: int8[N_UE]      - channel quality indicators
    SINR: float32[N_UE]  - signal-to-interference-plus-noise ratio
    cell: int16[N_UE]    - cell assignments

Outputs:
    R: float32[N_UE]          - achievable rate per UE
    confidence: float32[N_UE] - rate estimation confidence

Compute Requirements:
    - CQI → MCS lookup
    - Nonlinear SINR adjustments
    - Per-UE stochastic fading simulation
"""

import numpy as np

from task_base import GlobalConfig, Task


class T2LinkQualityMap(Task):
    """Map channel quality to achievable rates with fading simulation."""

    def __init__(self, config: dict = None, global_config: GlobalConfig = None):
        super().__init__(config or {}, global_config)
        self.n_fading_samples = config.get("n_fading_samples", 50) if config else 50

        # CQI to MCS mapping table (3GPP-style)
        self.cqi_to_mcs = np.array([
            0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14
        ], dtype=np.int8)

        # MCS to spectral efficiency (bits/symbol)
        self.mcs_to_se = np.array([
            0.1523, 0.2344, 0.3770, 0.6016, 0.8770, 1.1758, 1.4766,
            1.9141, 2.4063, 2.7305, 3.3223, 3.9023, 4.5234, 5.1152,
            5.5547, 5.9980
        ], dtype=np.float32)

    def _deserialize(self, inputs: dict) -> dict:
        """Deserialize input bytes to numpy arrays."""
        data = self.deserialize_dict(inputs["data"])
        return {
            "CQI": data["CQI"],
            "SINR": data["SINR"],
            "cell": data["cell"],
        }

    def _compute(self, data: dict) -> dict:
        """
        Compute achievable rates with fading simulation.

        Performs:
        - CQI → MCS → Spectral Efficiency lookup
        - SINR-based rate calculation
        - Stochastic Rayleigh fading simulation
        - Confidence estimation via Monte Carlo
        """
        N_UE = self.N_UE
        N_CELL = self.N_CELL

        CQI = data["CQI"]
        SINR = data["SINR"]
        cell = data["cell"]

        # CQI → MCS lookup
        MCS = self.cqi_to_mcs[CQI]

        # MCS → Spectral Efficiency
        SE = self.mcs_to_se[MCS]

        # Shannon capacity with SINR (theoretical upper bound)
        sinr_linear = 10 ** (SINR / 10.0)
        shannon_capacity = np.log2(1 + sinr_linear).astype(np.float32)

        # Combine SE with Shannon for practical rate
        base_rate = np.minimum(SE, shannon_capacity)

        # Nonlinear SINR adjustments
        # High SINR: diminishing returns
        # Low SINR: rapid degradation
        sinr_factor = np.zeros(N_UE, dtype=np.float32)
        for ue in range(N_UE):
            s = SINR[ue]
            if s < 0:
                sinr_factor[ue] = 0.5 * np.exp(s / 5.0)
            elif s < 10:
                sinr_factor[ue] = 0.5 + 0.05 * s
            elif s < 20:
                sinr_factor[ue] = 1.0 + 0.02 * (s - 10)
            else:
                sinr_factor[ue] = 1.2 + 0.005 * (s - 20)

        adjusted_rate = base_rate * sinr_factor

        # Per-UE stochastic Rayleigh fading simulation
        R_samples = np.zeros((N_UE, self.n_fading_samples), dtype=np.float32)

        for sample in range(self.n_fading_samples):
            # Rayleigh fading coefficient (complex Gaussian)
            h_real = np.random.normal(0, 1, size=N_UE)
            h_imag = np.random.normal(0, 1, size=N_UE)
            h_mag_sq = h_real**2 + h_imag**2  # Exponential distribution

            # Faded SINR
            sinr_faded = sinr_linear * h_mag_sq
            sinr_faded_db = 10 * np.log10(sinr_faded + 1e-10)

            # Recalculate rate with faded SINR
            capacity_faded = np.log2(1 + sinr_faded).astype(np.float32)
            rate_faded = np.minimum(SE, capacity_faded)

            # Apply nonlinear adjustment
            for ue in range(N_UE):
                s = sinr_faded_db[ue]
                if s < 0:
                    factor = 0.5 * np.exp(s / 5.0)
                elif s < 10:
                    factor = 0.5 + 0.05 * s
                elif s < 20:
                    factor = 1.0 + 0.02 * (s - 10)
                else:
                    factor = 1.2 + 0.005 * (s - 20)
                R_samples[ue, sample] = rate_faded[ue] * factor

        # Final rate: mean over fading samples
        R = np.mean(R_samples, axis=1).astype(np.float32)

        # Confidence: inverse of coefficient of variation
        R_std = np.std(R_samples, axis=1)
        R_mean = np.mean(R_samples, axis=1)
        cv = R_std / (R_mean + 1e-8)
        confidence = (1.0 / (1.0 + cv)).astype(np.float32)

        # Cell-based correlation adjustment
        # UEs in same cell experience correlated fading
        for c in range(N_CELL):
            mask = cell == c
            if np.sum(mask) > 1:
                cell_mean_conf = np.mean(confidence[mask])
                # Blend individual confidence with cell average
                confidence[mask] = 0.7 * confidence[mask] + 0.3 * cell_mean_conf

        return {
            "R": R,
            "confidence": confidence,
        }

    def _serialize(self, outputs: dict) -> bytes:
        """Serialize outputs to bytes."""
        return self.serialize_dict(outputs)


if __name__ == "__main__":
    np.random.seed(0)

    print("=== T2 Link Quality Map Test Harness ===\n")

    cfg = GlobalConfig.get_global()

    # Generate synthetic inputs
    CQI = np.random.randint(0, 16, size=cfg.N_UE, dtype=np.int8)
    SINR = np.random.uniform(-5, 25, size=cfg.N_UE).astype(np.float32)
    cell = np.random.randint(0, cfg.N_CELL, size=cfg.N_UE, dtype=np.int16)

    input_data = {
        "CQI": CQI,
        "SINR": SINR,
        "cell": cell,
    }

    inputs = {"data": Task.serialize_dict(input_data)}

    task = T2LinkQualityMap()
    result = task.run(inputs)

    print("Metrics:")
    for key, value in result["metrics"].items():
        print(f"  {key}: {value}")

    outputs = Task.deserialize_dict(result["outputs"])
    print("\nOutputs:")
    for key, value in outputs.items():
        print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
        print(f"       min={value.min():.4f}, max={value.max():.4f}, mean={value.mean():.4f}")

    # Validate output shapes and dtypes
    assert outputs["R"].shape == (cfg.N_UE,)
    assert outputs["R"].dtype == np.float32
    assert outputs["confidence"].shape == (cfg.N_UE,)
    assert outputs["confidence"].dtype == np.float32

    print("\n=== All assertions passed ===")
