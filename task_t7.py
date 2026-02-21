"""
T7 — Metrics and Feedback

Inputs:
    Q_before: float32[N_UE]        - queue lengths before service
    Q_after: float32[N_UE]         - queue lengths after service
    served: float32[N_UE]          - actual bytes served
    B: float32[N_CELL, N_SLICE]    - PRB budget allocation

Outputs:
    throughput: float32[N_SLICE]   - total throughput per slice
    mean_Q: float32[N_SLICE]       - mean queue length per slice
    violations: int32[N_SLICE]     - SLA violation count per slice

Compute Requirements:
    - KPI aggregation
    - Tail statistics per slice
"""

import numpy as np

from task_base import GlobalConfig, Task


class T7MetricsFeedback(Task):
    """Compute performance metrics and SLA violation detection."""

    def __init__(self, config: dict = None, global_config: GlobalConfig = None):
        super().__init__(config or {}, global_config)
        # SLA thresholds per slice (different QoS classes)
        # Dynamically size based on N_SLICE
        default_queue_thresholds = [100, 200, 500, 1000, 2000]
        default_latency_thresholds = [10, 20, 50, 100, 200]

        if config and "queue_thresholds" in config:
            self.queue_thresholds = config["queue_thresholds"]
        else:
            # Extend or truncate to match N_SLICE
            if self.N_SLICE <= len(default_queue_thresholds):
                self.queue_thresholds = default_queue_thresholds[:self.N_SLICE]
            else:
                self.queue_thresholds = default_queue_thresholds + [2000] * (self.N_SLICE - len(default_queue_thresholds))

        if config and "latency_thresholds" in config:
            self.latency_thresholds = config["latency_thresholds"]
        else:
            if self.N_SLICE <= len(default_latency_thresholds):
                self.latency_thresholds = default_latency_thresholds[:self.N_SLICE]
            else:
                self.latency_thresholds = default_latency_thresholds + [200] * (self.N_SLICE - len(default_latency_thresholds))

    def _deserialize(self, inputs: dict) -> dict:
        """Deserialize input bytes to numpy arrays."""
        data = self.deserialize_dict(inputs["data"])
        return {
            "Q_before": data["Q_before"],
            "Q_after": data["Q_after"],
            "served": data["served"],
            "B": data["B"],
            "slice": data["slice"],  # Need slice assignments
        }

    def _compute(self, data: dict) -> dict:
        """
        Compute KPIs and detect SLA violations.

        Performs:
        - Per-slice throughput aggregation
        - Queue statistics computation
        - SLA violation detection
        - Tail latency estimation
        """
        N_UE = self.N_UE
        N_CELL = self.N_CELL
        N_SLICE = self.N_SLICE

        Q_before = data["Q_before"]
        Q_after = data["Q_after"]
        served = data["served"]
        B = data["B"]
        slice_arr = data["slice"]

        # Initialize outputs
        throughput = np.zeros(N_SLICE, dtype=np.float64)
        mean_Q = np.zeros(N_SLICE, dtype=np.float64)
        violations = np.zeros(N_SLICE, dtype=np.int32)

        # Pass 1: Aggregate throughput per slice
        slice_counts = np.zeros(N_SLICE, dtype=np.int32)
        for ue in range(N_UE):
            s = slice_arr[ue]
            throughput[s] += served[ue]
            slice_counts[s] += 1

        # Pass 2: Compute mean queue per slice
        slice_queue_sum = np.zeros(N_SLICE, dtype=np.float64)
        for ue in range(N_UE):
            s = slice_arr[ue]
            slice_queue_sum[s] += Q_after[ue]

        for s in range(N_SLICE):
            if slice_counts[s] > 0:
                mean_Q[s] = slice_queue_sum[s] / slice_counts[s]

        # Pass 3: Detect SLA violations
        # Violation types:
        # 1. Queue exceeds threshold
        # 2. Throughput below minimum
        # 3. Tail latency exceeded

        for s in range(N_SLICE):
            queue_threshold = self.queue_thresholds[s]
            slice_violations = 0

            # Get UEs in this slice
            slice_mask = slice_arr == s
            slice_ues = np.where(slice_mask)[0]

            for ue in slice_ues:
                # Check queue violation
                if Q_after[ue] > queue_threshold:
                    slice_violations += 1

                # Check throughput violation (served too little)
                expected_service = Q_before[ue] * 0.1  # Expect to serve 10%
                if served[ue] < expected_service and Q_before[ue] > 10:
                    slice_violations += 1

            # Tail statistics: check 95th percentile queue
            if len(slice_ues) > 0:
                slice_queues = Q_after[slice_mask]
                p95_queue = np.percentile(slice_queues, 95)
                if p95_queue > queue_threshold * 2:
                    # Tail violation counts as violations proportional to excess
                    tail_violations = int((p95_queue - queue_threshold * 2) / 100)
                    slice_violations += tail_violations

            violations[s] = slice_violations

        # Pass 4: Additional KPI computation for feedback
        # Jain's fairness index per slice
        fairness = np.zeros(N_SLICE, dtype=np.float64)
        for s in range(N_SLICE):
            slice_mask = slice_arr == s
            if np.sum(slice_mask) > 1:
                slice_served = served[slice_mask]
                sum_sq = np.sum(slice_served) ** 2
                sq_sum = np.sum(slice_served ** 2)
                n = len(slice_served)
                if sq_sum > 0:
                    fairness[s] = sum_sq / (n * sq_sum)
                else:
                    fairness[s] = 1.0

        # Pass 5: Resource utilization analysis
        # Check if budget allocation was efficient
        for c in range(N_CELL):
            for s in range(N_SLICE):
                budget = B[c, s]
                # Could add budget efficiency metrics here
                # (comparing allocated vs. actually needed)

        # Pass 6: Queue dynamics analysis
        # Compute queue change statistics
        queue_delta = Q_after - Q_before
        for s in range(N_SLICE):
            slice_mask = slice_arr == s
            slice_delta = queue_delta[slice_mask]

            if len(slice_delta) > 0:
                # Growing queues indicate potential future violations
                growing = np.sum(slice_delta > 0)
                shrinking = np.sum(slice_delta < 0)

                if growing > shrinking * 2:
                    # More than 2x growing vs shrinking: warning
                    violations[s] += growing // 10

        # Pass 7: Cross-slice analysis
        # Check for slice starvation
        total_throughput = np.sum(throughput)
        if total_throughput > 0:
            for s in range(N_SLICE):
                expected_share = slice_counts[s] / N_UE
                actual_share = throughput[s] / total_throughput

                if actual_share < expected_share * 0.5 and slice_counts[s] > 100:
                    # Slice getting less than half expected share
                    violations[s] += 10

        return {
            "throughput": throughput.astype(np.float32),
            "mean_Q": mean_Q.astype(np.float32),
            "violations": violations.astype(np.int32),
        }

    def _serialize(self, outputs: dict) -> bytes:
        """Serialize outputs to bytes."""
        return self.serialize_dict(outputs)


if __name__ == "__main__":
    np.random.seed(0)

    print("=== T7 Metrics and Feedback Test Harness ===\n")

    cfg = GlobalConfig.get_global()

    # Generate synthetic inputs
    Q_before = np.random.exponential(scale=500, size=cfg.N_UE).astype(np.float32)
    served = np.random.uniform(0, 200, size=cfg.N_UE).astype(np.float32)
    served = np.minimum(served, Q_before)  # Can't serve more than queue
    Q_after = Q_before - served + np.random.poisson(50, size=cfg.N_UE).astype(np.float32)
    Q_after = np.maximum(0, Q_after)

    slice_arr = np.random.randint(0, cfg.N_SLICE, size=cfg.N_UE, dtype=np.int8)
    B = np.random.uniform(40, 70, size=(cfg.N_CELL, cfg.N_SLICE)).astype(np.float32)

    input_data = {
        "Q_before": Q_before,
        "Q_after": Q_after,
        "served": served,
        "B": B,
        "slice": slice_arr,
    }

    inputs = {"data": Task.serialize_dict(input_data)}

    task = T7MetricsFeedback()
    result = task.run(inputs)

    print("Metrics:")
    for key, value in result["metrics"].items():
        print(f"  {key}: {value}")

    outputs = Task.deserialize_dict(result["outputs"])
    print("\nOutputs:")
    for key, value in outputs.items():
        print(f"  {key}: {value}")

    # Validate output shapes and dtypes
    assert outputs["throughput"].shape == (cfg.N_SLICE,)
    assert outputs["throughput"].dtype == np.float32
    assert outputs["mean_Q"].shape == (cfg.N_SLICE,)
    assert outputs["mean_Q"].dtype == np.float32
    assert outputs["violations"].shape == (cfg.N_SLICE,)
    assert outputs["violations"].dtype == np.int32

    # Validate constraints
    assert np.all(outputs["throughput"] >= 0), "Negative throughput"
    assert np.all(outputs["mean_Q"] >= 0), "Negative mean queue"
    assert np.all(outputs["violations"] >= 0), "Negative violations"

    print("\n=== All assertions passed ===")
