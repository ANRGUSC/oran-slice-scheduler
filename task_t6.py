"""
T6 — Apply and Simulate Service

Inputs:
    Q: float32[N_UE]                - queue lengths (before service, passed through from T5)
    served_bytes: float32[N_UE]     - bytes served to each UE (from T5)
    slice: int8[N_UE]               - slice assignments (passed through from T5)
    B: float32[N_CELL, N_SLICE]     - PRB budgets (passed through from T5)

Outputs:
    Q_after: float32[N_UE]          - queue lengths after service
    served: float32[N_UE]           - actual bytes served (may differ from served_bytes)
    Q_before: float32[N_UE]         - pass-through queue lengths before service (for T7)
    slice: int8[N_UE]               - pass-through slice assignments (for T7)
    B: float32[N_CELL, N_SLICE]     - pass-through PRB budgets (for T7)

Compute Requirements:
    - Queue drain
    - Arrival simulation
    - Constraint enforcement
"""

import numpy as np

from task_base import GlobalConfig, Task


class T6ApplyService(Task):
    """Apply service to queues and simulate new arrivals."""

    def __init__(self, config: dict = None, global_config: GlobalConfig = None):
        super().__init__(config or {}, global_config)
        self.arrival_rate = config.get("arrival_rate", 0.5) if config else 0.5
        self.max_queue = config.get("max_queue", 10000) if config else 10000

    def _deserialize(self, inputs: dict) -> dict:
        """Deserialize input bytes to numpy arrays."""
        data = self.deserialize_dict(inputs["data"])
        return {
            "Q": data["Q"],
            "served_bytes": data["served_bytes"],
            "slice": data["slice"],
            "B": data["B"],
        }

    def _compute(self, data: dict) -> dict:
        """
        Apply service and simulate queue dynamics.

        Performs:
        - Queue drain based on served bytes
        - Stochastic arrival simulation
        - Constraint enforcement (non-negative, max queue)
        - Multiple simulation passes
        """
        N_UE = self.N_UE

        Q = data["Q"].copy()
        served_bytes = data["served_bytes"]

        # Track actual served (limited by queue)
        served = np.zeros(N_UE, dtype=np.float64)

        # Pass 1: Apply service (drain queues)
        for ue in range(N_UE):
            # Can't serve more than what's in queue
            actual_served = min(served_bytes[ue], Q[ue])
            served[ue] = actual_served
            Q[ue] -= actual_served

        # Pass 2: Simulate arrivals
        # Arrival rate varies based on current queue (self-regulating)
        for ue in range(N_UE):
            # Base arrival from Poisson process
            base_arrival = np.random.poisson(lam=100 * self.arrival_rate)

            # Queue-dependent modulation (higher queue = lower arrival rate)
            # This models admission control or user behavior
            queue_factor = np.exp(-Q[ue] / self.max_queue)
            modulated_arrival = base_arrival * (0.5 + 0.5 * queue_factor)

            # Add some variance
            noise = np.random.normal(0, 10)
            arrival = max(0, modulated_arrival + noise)

            Q[ue] += arrival

        # Pass 3: Constraint enforcement
        for ue in range(N_UE):
            # Non-negative constraint
            Q[ue] = max(0, Q[ue])

            # Max queue constraint (with overflow handling)
            if Q[ue] > self.max_queue:
                # Simulate packet drops
                Q[ue] = self.max_queue

        # Pass 4: Stochastic jitter simulation
        # Models timing variations and retransmissions
        for ue in range(N_UE):
            jitter = np.random.normal(0, 5)
            Q[ue] += jitter
            Q[ue] = max(0, Q[ue])

        # Pass 5: Correlate neighboring UEs (spatial correlation)
        # UEs are implicitly ordered; nearby UEs experience similar conditions
        Q_smoothed = Q.copy()
        window = 10
        for ue in range(N_UE):
            start = max(0, ue - window)
            end = min(N_UE, ue + window + 1)
            neighbors = Q[start:end]
            # Blend individual queue with neighborhood average
            neighborhood_avg = np.mean(neighbors)
            Q_smoothed[ue] = 0.9 * Q[ue] + 0.1 * neighborhood_avg

        Q = Q_smoothed

        # Pass 6: Apply non-linear queue dynamics
        # Models priority queueing effects
        for ue in range(N_UE):
            if Q[ue] < 100:
                # Low queue: minor adjustments
                Q[ue] *= (1.0 + 0.01 * np.random.randn())
            elif Q[ue] < 1000:
                # Medium queue: moderate dynamics
                Q[ue] *= (1.0 + 0.02 * np.random.randn())
            else:
                # High queue: aggressive dynamics
                Q[ue] *= (1.0 + 0.05 * np.random.randn())

            Q[ue] = max(0, min(self.max_queue, Q[ue]))

        # Pass 7: Final consistency check
        for ue in range(N_UE):
            # Ensure served doesn't exceed original queue
            served[ue] = min(served[ue], data["Q"][ue])
            served[ue] = max(0, served[ue])

        return {
            "Q_after": Q.astype(np.float32),
            "served": served.astype(np.float32),
            "Q_before": data["Q"],
            "slice": data["slice"],
            "B": data["B"],
        }

    def _serialize(self, outputs: dict) -> bytes:
        """Serialize outputs to bytes."""
        return self.serialize_dict(outputs)


if __name__ == "__main__":
    np.random.seed(0)

    print("=== T6 Apply and Simulate Service Test Harness ===\n")

    cfg = GlobalConfig.get_global()

    # Generate synthetic inputs
    Q = np.random.exponential(scale=500, size=cfg.N_UE).astype(np.float32)
    served_bytes = np.random.uniform(0, 200, size=cfg.N_UE).astype(np.float32)
    slice_arr = np.random.randint(0, cfg.N_SLICE, size=cfg.N_UE, dtype=np.int8)
    B = np.random.uniform(40, 70, size=(cfg.N_CELL, cfg.N_SLICE)).astype(np.float32)

    # Some UEs have served_bytes > Q (to test clamping)
    for i in range(100):
        served_bytes[i] = Q[i] * 1.5

    input_data = {
        "Q": Q,
        "served_bytes": served_bytes,
        "slice": slice_arr,
        "B": B,
    }

    inputs = {"data": Task.serialize_dict(input_data)}

    task = T6ApplyService()
    result = task.run(inputs)

    print("Metrics:")
    for key, value in result["metrics"].items():
        print(f"  {key}: {value}")

    outputs = Task.deserialize_dict(result["outputs"])
    print("\nOutputs:")
    for key, value in outputs.items():
        print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
        print(f"       min={value.min():.2f}, max={value.max():.2f}, mean={value.mean():.2f}")

    # Validate output shapes and dtypes
    assert outputs["Q_after"].shape == (cfg.N_UE,)
    assert outputs["Q_after"].dtype == np.float32
    assert outputs["served"].shape == (cfg.N_UE,)
    assert outputs["served"].dtype == np.float32

    # Validate constraints
    assert np.all(outputs["Q_after"] >= 0), "Negative queue detected"
    assert np.all(outputs["served"] >= 0), "Negative served detected"
    assert np.all(outputs["served"] <= Q), "Served exceeds original queue"

    print("\n=== All assertions passed ===")
