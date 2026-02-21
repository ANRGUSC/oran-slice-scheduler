"""
T3 — Inter-Slice Budget Allocation

Inputs:
    D: float32[N_CELL, N_SLICE, TIME_HORIZON] - demand predictions

Outputs:
    B: float32[N_CELL, N_SLICE]        - PRB budget allocation per slice
    dual_vars: float32[N_CELL, N_SLICE] - dual variables from optimization

Compute Requirements:
    - Collapse time horizon
    - Per-cell constrained optimization
    - Iterative solver (explicit loops required)
"""

import numpy as np

from task_base import GlobalConfig, Task


class T3InterSliceBudget(Task):
    """Allocate PRB budgets across slices using constrained optimization."""

    def __init__(self, config: dict = None, global_config: GlobalConfig = None):
        super().__init__(config or {}, global_config)
        self.max_iterations = config.get("max_iterations", 100) if config else 100
        self.tolerance = config.get("tolerance", 1e-6) if config else 1e-6
        self.step_size = config.get("step_size", 0.1) if config else 0.1

    def _deserialize(self, inputs: dict) -> dict:
        """Deserialize input bytes to numpy arrays."""
        data = self.deserialize_dict(inputs["data"])
        return {"D": data["D"]}

    def _compute(self, data: dict) -> dict:
        """
        Solve PRB budget allocation via iterative optimization.

        Performs:
        - Time horizon collapse (weighted aggregation)
        - Per-cell water-filling style optimization
        - Dual ascent for constraint satisfaction
        """
        N_CELL = self.N_CELL
        N_SLICE = self.N_SLICE
        N_PRB = self.N_PRB
        TIME_HORIZON = self.TIME_HORIZON

        D = data["D"]

        # Collapse time horizon with exponential weighting
        # More weight on near-term predictions
        time_weights = np.exp(-0.1 * np.arange(TIME_HORIZON))
        time_weights = time_weights / np.sum(time_weights)

        D_collapsed = np.zeros((N_CELL, N_SLICE), dtype=np.float64)
        for t in range(TIME_HORIZON):
            D_collapsed += time_weights[t] * D[:, :, t]

        # Normalize demand per cell
        D_normalized = np.zeros_like(D_collapsed)
        for c in range(N_CELL):
            cell_total = np.sum(D_collapsed[c, :]) + 1e-8
            D_normalized[c, :] = D_collapsed[c, :] / cell_total

        # Initialize budget allocation proportionally
        B = np.zeros((N_CELL, N_SLICE), dtype=np.float64)
        for c in range(N_CELL):
            B[c, :] = N_PRB * D_normalized[c, :]

        # Initialize dual variables (Lagrange multipliers for constraints)
        dual_vars = np.zeros((N_CELL, N_SLICE), dtype=np.float64)

        # Minimum PRB guarantee per slice (5% of total)
        min_prb = 0.05 * N_PRB

        # Iterative dual ascent optimization
        for iteration in range(self.max_iterations):
            B_old = B.copy()

            for c in range(N_CELL):
                # Compute gradient of objective (maximize utility)
                # Utility = sum of log(B_s) weighted by demand
                gradient = np.zeros(N_SLICE, dtype=np.float64)

                for s in range(N_SLICE):
                    # Log utility gradient
                    if B[c, s] > 1e-8:
                        gradient[s] = D_normalized[c, s] / B[c, s]
                    else:
                        gradient[s] = D_normalized[c, s] * 1e8

                    # Add dual variable contribution
                    gradient[s] -= dual_vars[c, s]

                # Update B with gradient step
                B[c, :] += self.step_size * gradient

                # Project onto constraints
                # 1. Non-negativity and minimum guarantee
                B[c, :] = np.maximum(B[c, :], min_prb)

                # 2. Sum constraint: total PRBs per cell = N_PRB
                excess = np.sum(B[c, :]) - N_PRB
                if excess > 0:
                    # Proportionally reduce allocations above minimum
                    reducible = B[c, :] - min_prb
                    total_reducible = np.sum(reducible)
                    if total_reducible > 1e-8:
                        reduction_fraction = excess / total_reducible
                        reduction_fraction = min(reduction_fraction, 1.0)
                        B[c, :] -= reducible * reduction_fraction

                # Ensure exact constraint satisfaction
                B[c, :] = B[c, :] * (N_PRB / (np.sum(B[c, :]) + 1e-8))

                # Update dual variables (dual ascent)
                for s in range(N_SLICE):
                    # Dual update for minimum PRB constraint
                    constraint_violation = min_prb - B[c, s]
                    dual_vars[c, s] += 0.01 * constraint_violation
                    dual_vars[c, s] = max(0, dual_vars[c, s])

            # Check convergence
            change = np.max(np.abs(B - B_old))
            if change < self.tolerance:
                break

        # Additional refinement passes
        for _ in range(10):
            for c in range(N_CELL):
                # Water-filling refinement
                water_level = np.mean(B[c, :])
                for s in range(N_SLICE):
                    target = water_level * (D_normalized[c, s] / (np.mean(D_normalized[c, :]) + 1e-8))
                    B[c, s] = 0.9 * B[c, s] + 0.1 * target
                    B[c, s] = max(min_prb, B[c, s])

                # Re-normalize to satisfy constraint
                B[c, :] = B[c, :] * (N_PRB / (np.sum(B[c, :]) + 1e-8))

        return {
            "B": B.astype(np.float32),
            "dual_vars": dual_vars.astype(np.float32),
        }

    def _serialize(self, outputs: dict) -> bytes:
        """Serialize outputs to bytes."""
        return self.serialize_dict(outputs)


if __name__ == "__main__":
    np.random.seed(0)

    print("=== T3 Inter-Slice Budget Allocation Test Harness ===\n")

    cfg = GlobalConfig.get_global()

    # Generate synthetic demand predictions
    D = np.random.exponential(scale=100, size=(cfg.N_CELL, cfg.N_SLICE, cfg.TIME_HORIZON)).astype(np.float32)

    input_data = {"D": D}
    inputs = {"data": Task.serialize_dict(input_data)}

    task = T3InterSliceBudget()
    result = task.run(inputs)

    print("Metrics:")
    for key, value in result["metrics"].items():
        print(f"  {key}: {value}")

    outputs = Task.deserialize_dict(result["outputs"])
    print("\nOutputs:")
    for key, value in outputs.items():
        print(f"  {key}: shape={value.shape}, dtype={value.dtype}")

    B = outputs["B"]
    print("\nBudget Allocation per Cell:")
    for c in range(cfg.N_CELL):
        print(f"  Cell {c}: {B[c, :]} (sum={np.sum(B[c, :]):.2f})")

    # Validate output shapes and dtypes
    assert outputs["B"].shape == (cfg.N_CELL, cfg.N_SLICE)
    assert outputs["B"].dtype == np.float32
    assert outputs["dual_vars"].shape == (cfg.N_CELL, cfg.N_SLICE)
    assert outputs["dual_vars"].dtype == np.float32

    # Validate constraints: sum per cell should be N_PRB
    for c in range(cfg.N_CELL):
        assert np.abs(np.sum(B[c, :]) - cfg.N_PRB) < 1.0, f"Cell {c} budget sum != N_PRB"

    print("\n=== All assertions passed ===")
