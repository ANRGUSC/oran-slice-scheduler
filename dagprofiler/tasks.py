"""
dagprofiler-compatible task wrappers for the O-RAN slice scheduler DAG.

Each class adapts the original T0-T7 implementation to the dagprofiler
Task interface by declaring explicit I/O schemas and bridging to the
original _compute() logic.

Field routing (auto-detected by dagprofiler from inputs/outputs declarations):
    T0 → T1  : Q, cell, slice, features
    T0 → T2  : CQI, SINR, cell
    T0 → T4  : Q, slice, features
    T0 → T5  : Q, cell, slice
    T1 → T3  : D
    T2 → T4  : R
    T2 → T5  : R
    T3 → T5  : B
    T4 → T5  : W
    T5 → T6  : served_bytes, Q, slice, B
    T6 → T7  : Q_after, served, Q_before, slice, B
"""

import sys
from pathlib import Path

# Add project root so original task modules (task_t*.py, task_base.py) can be imported
_PROJECT_ROOT = Path(__file__).parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dagprofiler import Config, Task
from task_base import GlobalConfig
from task_t0 import T0CollectState as _T0
from task_t1 import T1TrafficPredict as _T1
from task_t2 import T2LinkQualityMap as _T2
from task_t3 import T3InterSliceBudget as _T3
from task_t4 import T4BuildUEWeights as _T4
from task_t5 import T5IntraSliceScheduling as _T5
from task_t6 import T6ApplyService as _T6
from task_t7 import T7MetricsFeedback as _T7


def _to_global_config(cfg: Config) -> GlobalConfig:
    """Convert a dagprofiler Config to a GlobalConfig."""
    return GlobalConfig(
        n_ue=cfg.get("N_UE", 10_000),
        n_cell=cfg.get("N_CELL", 7),
        n_slice=cfg.get("N_SLICE", 5),
        n_prb=cfg.get("N_PRB", 275),
        time_horizon=cfg.get("TIME_HORIZON", 10),
        k=cfg.get("K", 12),
    )


class T0CollectState(Task):
    """Collect and synthesize UE state (synthetic generation, no inputs)."""

    inputs = []
    outputs = ["Q", "CQI", "SINR", "cell", "slice", "features"]
    config_deps = ["N_UE", "N_CELL", "N_SLICE", "K"]

    def compute(self, cfg=None, **inputs):
        gc = _to_global_config(cfg or Config())
        return _T0(global_config=gc)._compute({})

    @staticmethod
    def estimate_instructions(cfg):
        N_UE = cfg.get("N_UE", 10_000)
        N_CELL = cfg.get("N_CELL", 7)
        K = cfg.get("K", 12)
        return (
            N_UE * 5 +           # Queue generation
            N_UE * 5 * 5 +       # Queue normalization (5 passes)
            N_UE +               # CQI generation
            N_UE * 3 +           # CQI to SINR mapping
            N_UE * 3 * 3 +       # SINR adjustments (3 passes)
            N_UE * N_CELL +      # Cell assignment
            N_UE * 2 +           # Slice assignment
            N_UE * K * 12 +      # Feature computation
            N_UE * K * 3 * 5     # Feature normalization (3 passes)
        )


class T1TrafficPredict(Task):
    """Predict traffic demand across cells and slices over a time horizon."""

    inputs = ["Q", "cell", "slice", "features"]
    outputs = ["D", "variance"]
    config_deps = ["N_UE", "N_CELL", "N_SLICE", "TIME_HORIZON"]

    def compute(self, cfg=None, **inputs):
        gc = _to_global_config(cfg or Config())
        return _T1(global_config=gc)._compute(inputs)

    @staticmethod
    def estimate_instructions(cfg):
        N_UE = cfg.get("N_UE", 10_000)
        N_CELL = cfg.get("N_CELL", 7)
        N_SLICE = cfg.get("N_SLICE", 5)
        TIME_HORIZON = cfg.get("TIME_HORIZON", 10)
        return (
            N_UE * 3 +                              # Queue aggregation
            N_CELL * N_SLICE * TIME_HORIZON * 10 +  # Time-series prediction
            N_CELL * N_SLICE * 100 * 5 +            # Monte-Carlo (100 samples)
            N_CELL * N_SLICE * TIME_HORIZON * 3 * 3 # Smoothing (3 passes)
        )


class T2LinkQualityMap(Task):
    """Map channel quality to achievable rates with fading simulation."""

    inputs = ["CQI", "SINR", "cell"]
    outputs = ["R", "confidence"]
    config_deps = ["N_UE"]

    def compute(self, cfg=None, **inputs):
        gc = _to_global_config(cfg or Config())
        return _T2(global_config=gc)._compute(inputs)

    @staticmethod
    def estimate_instructions(cfg):
        N_UE = cfg.get("N_UE", 10_000)
        return (
            N_UE * 2 +      # CQI to MCS lookup
            N_UE * 5 +      # Shannon capacity
            N_UE * 10 +     # Nonlinear SINR adjustment
            N_UE * 50 * 15 + # Fading simulation (50 samples)
            N_UE * 5        # Confidence calculation
        )


class T3InterSliceBudget(Task):
    """Allocate PRB budgets across slices via constrained optimization."""

    inputs = ["D"]
    outputs = ["B", "dual_vars"]
    config_deps = ["N_CELL", "N_SLICE", "TIME_HORIZON"]

    def compute(self, cfg=None, **inputs):
        gc = _to_global_config(cfg or Config())
        return _T3(global_config=gc)._compute(inputs)

    @staticmethod
    def estimate_instructions(cfg):
        N_CELL = cfg.get("N_CELL", 7)
        N_SLICE = cfg.get("N_SLICE", 5)
        TIME_HORIZON = cfg.get("TIME_HORIZON", 10)
        return (
            TIME_HORIZON * 2 +           # Time horizon collapse
            N_CELL * N_SLICE * 5 +       # Demand normalization
            N_CELL * N_SLICE * 100 * 15 + # Iterative optimization (100 iters)
            N_CELL * N_SLICE * 10 * 8    # Refinement passes
        )


class T4BuildUEWeights(Task):
    """Compute proportional-fair scheduling weights per UE."""

    inputs = ["Q", "R", "slice", "features"]
    outputs = ["W", "slice_norm"]
    config_deps = ["N_UE", "N_SLICE", "K"]

    def compute(self, cfg=None, **inputs):
        gc = _to_global_config(cfg or Config())
        return _T4(global_config=gc)._compute(inputs)

    @staticmethod
    def estimate_instructions(cfg):
        N_UE = cfg.get("N_UE", 10_000)
        K = cfg.get("K", 12)
        return (
            N_UE * K +  # Historical throughput
            N_UE * 5 +  # PF utility (pass 1)
            N_UE * 3 +  # Queue adjustment (pass 2)
            N_UE * 3 +  # Rate adjustment (pass 3)
            N_UE * K +  # Feature priority (pass 4)
            N_UE * 5 +  # Nonlinear transform (pass 5)
            N_UE * 3 +  # Slice normalization
            N_UE * 5    # Final smoothing (passes 6-7)
        )


class T5IntraSliceScheduling(Task):
    """Assign PRBs to UEs within each slice; pass through Q, slice, B for T6."""

    inputs = ["Q", "cell", "slice", "R", "W", "B"]
    outputs = ["assignments", "served_bytes", "Q", "slice", "B"]
    config_deps = ["N_UE", "N_CELL", "N_SLICE", "N_PRB"]

    def compute(self, cfg=None, **inputs):
        gc = _to_global_config(cfg or Config())
        return _T5(global_config=gc)._compute(inputs)

    @staticmethod
    def estimate_instructions(cfg):
        N_UE = cfg.get("N_UE", 10_000)
        N_CELL = cfg.get("N_CELL", 7)
        N_SLICE = cfg.get("N_SLICE", 5)
        N_PRB = cfg.get("N_PRB", 275)
        return (
            N_UE +                       # Build UE lists
            N_CELL * N_SLICE * N_PRB * 10 + # PRB assignment loops
            N_CELL * N_PRB * 5          # Interference calculation
        )


class T6ApplyService(Task):
    """Apply service, simulate queue dynamics; pass through slice, B for T7."""

    inputs = ["Q", "served_bytes", "slice", "B"]
    outputs = ["Q_after", "served", "Q_before", "slice", "B"]
    config_deps = ["N_UE"]

    def compute(self, cfg=None, **inputs):
        gc = _to_global_config(cfg or Config())
        return _T6(global_config=gc)._compute(inputs)

    @staticmethod
    def estimate_instructions(cfg):
        N_UE = cfg.get("N_UE", 10_000)
        return (
            N_UE * 3 +  # Service application (pass 1)
            N_UE * 5 +  # Arrival simulation (pass 2)
            N_UE * 3 +  # Constraint enforcement (pass 3)
            N_UE * 2 +  # Jitter simulation (pass 4)
            N_UE * 20 + # Spatial correlation (pass 5)
            N_UE * 5 +  # Nonlinear dynamics (pass 6)
            N_UE * 3    # Consistency check (pass 7)
        )


class T7MetricsFeedback(Task):
    """Aggregate per-slice KPIs: throughput, mean queue length, SLA violations."""

    inputs = ["Q_before", "Q_after", "served", "B", "slice"]
    outputs = ["throughput", "mean_Q", "violations"]
    config_deps = ["N_UE", "N_CELL", "N_SLICE"]

    def compute(self, cfg=None, **inputs):
        gc = _to_global_config(cfg or Config())
        return _T7(global_config=gc)._compute(inputs)

    @staticmethod
    def estimate_instructions(cfg):
        N_UE = cfg.get("N_UE", 10_000)
        N_CELL = cfg.get("N_CELL", 7)
        N_SLICE = cfg.get("N_SLICE", 5)
        return (
            N_UE * 2 +          # Throughput aggregation
            N_UE * 2 +          # Queue statistics
            N_UE * 5 +          # SLA violation detection
            N_SLICE * 10 +      # Fairness computation
            N_CELL * N_SLICE * 2 + # Resource utilization
            N_UE * 3 +          # Queue dynamics
            N_SLICE * 5         # Cross-slice analysis
        )
