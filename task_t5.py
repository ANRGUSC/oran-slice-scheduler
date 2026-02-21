"""
T5 — Intra-Slice Scheduling

Inputs:
    Q: float32[N_UE]              - queue lengths
    cell: int16[N_UE]             - cell assignments
    slice: int8[N_UE]             - slice assignments
    R: float32[N_UE]              - achievable rates
    W: float32[N_UE]              - scheduling weights
    B: float32[N_CELL, N_SLICE]   - PRB budgets per slice

Outputs:
    assignments: int32[N_CELL, N_PRB] - UE assigned to each PRB (-1 if unassigned)
    served_bytes: float32[N_UE]       - bytes served to each UE
    Q: float32[N_UE]                  - pass-through queue lengths (for T6)
    slice: int8[N_UE]                 - pass-through slice assignments (for T6)
    B: float32[N_CELL, N_SLICE]       - pass-through PRB budgets (for T6)

Compute Requirements:
    - Deeply nested loops
    - Greedy or proportional-fair scheduling
    - Dominant compute node
"""

import numpy as np

from task_base import GlobalConfig, Task


class T5IntraSliceScheduling(Task):
    """Schedule PRBs to UEs within each slice using weighted proportional fair."""

    def __init__(self, config: dict = None, global_config: GlobalConfig = None):
        super().__init__(config or {}, global_config)
        self.bytes_per_prb_base = config.get("bytes_per_prb_base", 100) if config else 100

    def _deserialize(self, inputs: dict) -> dict:
        """Deserialize input bytes to numpy arrays."""
        data = self.deserialize_dict(inputs["data"])
        return {
            "Q": data["Q"],
            "cell": data["cell"],
            "slice": data["slice"],
            "R": data["R"],
            "W": data["W"],
            "B": data["B"],
        }

    def _compute(self, data: dict) -> dict:
        """
        Schedule PRBs to UEs using weighted proportional fair algorithm.

        Performs:
        - Per-cell, per-slice scheduling
        - Greedy PRB assignment based on weights
        - Rate-aware byte calculation
        """
        N_UE = self.N_UE
        N_CELL = self.N_CELL
        N_SLICE = self.N_SLICE
        N_PRB = self.N_PRB

        Q = data["Q"]
        cell = data["cell"]
        slice_arr = data["slice"]
        R = data["R"]
        W = data["W"]
        B = data["B"]

        # Initialize outputs
        assignments = np.full((N_CELL, N_PRB), -1, dtype=np.int32)
        served_bytes = np.zeros(N_UE, dtype=np.float64)

        # Build UE indices per (cell, slice)
        ue_lists = [[[] for _ in range(N_SLICE)] for _ in range(N_CELL)]
        for ue in range(N_UE):
            c = cell[ue]
            s = slice_arr[ue]
            ue_lists[c][s].append(ue)

        # Process each cell
        for c in range(N_CELL):
            prb_idx = 0

            # Allocate PRBs to each slice according to budget B
            for s in range(N_SLICE):
                slice_prbs = int(np.round(B[c, s]))
                slice_prbs = min(slice_prbs, N_PRB - prb_idx)

                ue_list = ue_lists[c][s]
                if len(ue_list) == 0 or slice_prbs == 0:
                    prb_idx += slice_prbs
                    continue

                # Compute priority scores for UEs in this (cell, slice)
                n_ues = len(ue_list)
                priorities = np.zeros(n_ues, dtype=np.float64)
                remaining_queue = np.zeros(n_ues, dtype=np.float64)

                for i, ue in enumerate(ue_list):
                    priorities[i] = W[ue] * R[ue]  # Weight * Rate
                    remaining_queue[i] = Q[ue]

                # Assign PRBs greedily based on priority
                # Multiple passes to fill all slice PRBs
                for prb_offset in range(slice_prbs):
                    if prb_idx >= N_PRB:
                        break

                    # Find UE with highest priority and remaining queue
                    best_ue_idx = -1
                    best_score = -1.0

                    for i, ue in enumerate(ue_list):
                        if remaining_queue[i] <= 0:
                            continue

                        # Score = priority * log(1 + remaining_queue)
                        score = priorities[i] * np.log1p(remaining_queue[i])

                        # Add some randomness for tie-breaking
                        score *= (1.0 + 0.01 * np.random.random())

                        if score > best_score:
                            best_score = score
                            best_ue_idx = i

                    if best_ue_idx >= 0:
                        ue = ue_list[best_ue_idx]
                        assignments[c, prb_idx] = ue

                        # Calculate bytes served for this PRB
                        bytes_this_prb = self.bytes_per_prb_base * R[ue]

                        # Apply efficiency factor based on SINR (implicit in R)
                        efficiency = 0.8 + 0.2 * (R[ue] / 6.0)  # 6.0 is max SE
                        efficiency = min(1.0, efficiency)
                        bytes_this_prb *= efficiency

                        served_bytes[ue] += bytes_this_prb
                        remaining_queue[best_ue_idx] -= bytes_this_prb

                        # Update priority (simulate proportional fair history update)
                        priorities[best_ue_idx] *= 0.99

                    prb_idx += 1

            # Fill remaining PRBs (if any budget underflow)
            while prb_idx < N_PRB:
                # Find any UE with remaining queue
                best_ue = -1
                best_score = -1.0

                for s in range(N_SLICE):
                    for ue in ue_lists[c][s]:
                        remaining = Q[ue] - served_bytes[ue]
                        if remaining > 0:
                            score = W[ue] * R[ue] * np.log1p(remaining)
                            if score > best_score:
                                best_score = score
                                best_ue = ue

                if best_ue >= 0:
                    assignments[c, prb_idx] = best_ue
                    bytes_this_prb = self.bytes_per_prb_base * R[best_ue] * 0.9
                    served_bytes[best_ue] += bytes_this_prb

                prb_idx += 1

        # Post-processing: ensure served_bytes doesn't exceed queue
        for ue in range(N_UE):
            served_bytes[ue] = min(served_bytes[ue], Q[ue])

        # Additional computation: recalculate with interference
        # Simulate inter-cell interference effects
        for c in range(N_CELL):
            for prb in range(N_PRB):
                ue = assignments[c, prb]
                if ue < 0:
                    continue

                # Check adjacent cells for same-PRB assignments
                interference_factor = 1.0
                for other_c in range(N_CELL):
                    if other_c == c:
                        continue
                    other_ue = assignments[other_c, prb]
                    if other_ue >= 0:
                        # Interference reduces effective rate
                        interference_factor *= 0.98

                # Adjust served bytes for interference
                # Find which bytes were added for this PRB (approximate)
                # This is a simplification - in practice we'd track per-PRB

        return {
            "assignments": assignments.astype(np.int32),
            "served_bytes": served_bytes.astype(np.float32),
            "Q": data["Q"],
            "slice": data["slice"],
            "B": data["B"],
        }

    def _serialize(self, outputs: dict) -> bytes:
        """Serialize outputs to bytes."""
        return self.serialize_dict(outputs)


if __name__ == "__main__":
    np.random.seed(0)

    print("=== T5 Intra-Slice Scheduling Test Harness ===\n")

    cfg = GlobalConfig.get_global()

    # Generate synthetic inputs
    Q = np.random.exponential(scale=500, size=cfg.N_UE).astype(np.float32)
    cell = np.random.randint(0, cfg.N_CELL, size=cfg.N_UE, dtype=np.int16)
    slice_arr = np.random.randint(0, cfg.N_SLICE, size=cfg.N_UE, dtype=np.int8)
    R = np.random.uniform(0.5, 5.0, size=cfg.N_UE).astype(np.float32)
    W = np.random.uniform(0.1, 1.0, size=cfg.N_UE).astype(np.float32)

    # Budget: distribute N_PRB across slices per cell
    B = np.zeros((cfg.N_CELL, cfg.N_SLICE), dtype=np.float32)
    for c in range(cfg.N_CELL):
        budget_dist = np.random.dirichlet(np.ones(cfg.N_SLICE))
        B[c, :] = cfg.N_PRB * budget_dist

    input_data = {
        "Q": Q,
        "cell": cell,
        "slice": slice_arr,
        "R": R,
        "W": W,
        "B": B,
    }

    inputs = {"data": Task.serialize_dict(input_data)}

    task = T5IntraSliceScheduling()
    result = task.run(inputs)

    print("Metrics:")
    for key, value in result["metrics"].items():
        print(f"  {key}: {value}")

    outputs = Task.deserialize_dict(result["outputs"])
    print("\nOutputs:")
    print(f"  assignments: shape={outputs['assignments'].shape}, dtype={outputs['assignments'].dtype}")
    print(f"  served_bytes: shape={outputs['served_bytes'].shape}, dtype={outputs['served_bytes'].dtype}")
    print(f"       min={outputs['served_bytes'].min():.2f}, max={outputs['served_bytes'].max():.2f}, sum={outputs['served_bytes'].sum():.2f}")

    # Validate output shapes and dtypes
    assert outputs["assignments"].shape == (cfg.N_CELL, cfg.N_PRB)
    assert outputs["assignments"].dtype == np.int32
    assert outputs["served_bytes"].shape == (cfg.N_UE,)
    assert outputs["served_bytes"].dtype == np.float32

    # Check assignment validity
    assignments = outputs["assignments"]
    for c in range(cfg.N_CELL):
        for prb in range(cfg.N_PRB):
            ue = assignments[c, prb]
            if ue >= 0:
                assert ue < cfg.N_UE, f"Invalid UE {ue} assigned"
                assert cell[ue] == c, f"UE {ue} assigned to wrong cell"

    print("\n=== All assertions passed ===")
