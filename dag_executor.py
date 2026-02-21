"""
DAG Executor for the TaskDAG scheduling pipeline.

Wires tasks T0-T7 according to the DAG structure:
    T0 → {T1, T2, T4, T5}
    T1 → T3
    T2 → {T4, T5}
    T3 → T5
    T4 → T5
    T5 → T6 → T7

Handles data routing between tasks and collects execution metrics.

Output includes:
- Node weights: estimated instruction count per task
- Edge weights: data size in bits transferred between tasks

Supports:
- Configurable global parameters (N_UE, N_CELL, N_SLICE, etc.)
- Continuous ingestion pipeline with multiple loops
- Command-line interface for customization
"""

import argparse
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Union

import numpy as np

# Optional dashboard import
try:
    from dashboard import DashboardEvent, dashboard_events, start_server
    DASHBOARD_AVAILABLE = True
except ImportError:
    DASHBOARD_AVAILABLE = False

from task_base import Task, GlobalConfig
from task_t0 import T0CollectState
from task_t1 import T1TrafficPredict
from task_t2 import T2LinkQualityMap
from task_t3 import T3InterSliceBudget
from task_t4 import T4BuildUEWeights
from task_t5 import T5IntraSliceScheduling
from task_t6 import T6ApplyService
from task_t7 import T7MetricsFeedback


def convert_to_json_serializable(obj: Any) -> Any:
    """
    Recursively convert numpy arrays and other non-JSON-serializable types
    to JSON-serializable Python types.

    Args:
        obj: Object to convert (dict, list, numpy array, scalar, etc.)

    Returns:
        JSON-serializable version of the object
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, dict):
        return {str(k): convert_to_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_json_serializable(item) for item in obj]
    elif isinstance(obj, (int, float, str, bool, type(None))):
        return obj
    else:
        # Fallback: convert to string
        return str(obj)


def compute_instruction_estimates(cfg: GlobalConfig) -> dict:
    """
    Compute estimated instruction counts per task based on global configuration.

    Args:
        cfg: Global configuration with scale parameters

    Returns:
        Dictionary mapping task names to instruction count estimates
    """
    N_UE = cfg.N_UE
    N_CELL = cfg.N_CELL
    N_SLICE = cfg.N_SLICE
    N_PRB = cfg.N_PRB
    TIME_HORIZON = cfg.TIME_HORIZON
    K = cfg.K

    return {
        "T0": (
            N_UE * 5 +                          # Queue generation
            N_UE * 5 * 5 +                       # Queue normalization (5 passes)
            N_UE +                               # CQI generation
            N_UE * 3 +                           # CQI to SINR mapping
            N_UE * 3 * 3 +                       # SINR adjustments (3 passes)
            N_UE * N_CELL +                      # Cell assignment
            N_UE * 2 +                           # Slice assignment
            N_UE * K * 12 +                      # Feature computation
            N_UE * K * 3 * 5                     # Feature normalization (3 passes)
        ),
        "T1": (
            N_UE * 3 +                           # Queue aggregation
            N_CELL * N_SLICE * TIME_HORIZON * 10 +  # Time-series prediction
            N_CELL * N_SLICE * 100 * 5 +         # Monte-Carlo (100 samples)
            N_CELL * N_SLICE * TIME_HORIZON * 3 * 3  # Smoothing (3 passes)
        ),
        "T2": (
            N_UE * 2 +                           # CQI to MCS lookup
            N_UE * 5 +                           # Shannon capacity
            N_UE * 10 +                          # Nonlinear SINR adjustment
            N_UE * 50 * 15 +                     # Fading simulation (50 samples)
            N_UE * 5                             # Confidence calculation
        ),
        "T3": (
            TIME_HORIZON * 2 +                   # Time horizon collapse
            N_CELL * N_SLICE * 5 +               # Demand normalization
            N_CELL * N_SLICE * 100 * 15 +        # Iterative optimization (100 iters)
            N_CELL * N_SLICE * 10 * 8            # Refinement passes
        ),
        "T4": (
            N_UE * K +                           # Historical throughput
            N_UE * 5 +                           # PF utility (pass 1)
            N_UE * 3 +                           # Queue adjustment (pass 2)
            N_UE * 3 +                           # Rate adjustment (pass 3)
            N_UE * K +                           # Feature priority (pass 4)
            N_UE * 5 +                           # Nonlinear transform (pass 5)
            N_UE * 3 +                           # Slice normalization
            N_UE * 5                             # Final smoothing (passes 6-7)
        ),
        "T5": (
            N_UE +                               # Build UE lists
            N_CELL * N_SLICE * N_PRB * 10 +      # PRB assignment loops
            N_CELL * N_PRB * 5                   # Interference calculation
        ),
        "T6": (
            N_UE * 3 +                           # Service application (pass 1)
            N_UE * 5 +                           # Arrival simulation (pass 2)
            N_UE * 3 +                           # Constraint enforcement (pass 3)
            N_UE * 2 +                           # Jitter simulation (pass 4)
            N_UE * 20 +                          # Spatial correlation (pass 5)
            N_UE * 5 +                           # Nonlinear dynamics (pass 6)
            N_UE * 3                             # Consistency check (pass 7)
        ),
        "T7": (
            N_UE * 2 +                           # Throughput aggregation
            N_UE * 2 +                           # Queue statistics
            N_UE * 5 +                           # SLA violation detection
            N_SLICE * 10 +                       # Fairness computation
            N_CELL * N_SLICE * 2 +               # Resource utilization
            N_UE * 3 +                           # Queue dynamics
            N_SLICE * 5                          # Cross-slice analysis
        ),
    }


class DAGExecutor:
    """
    Executor for the RAN scheduling TaskDAG.

    Manages task instantiation, dependency resolution, data routing,
    and metrics collection.

    Supports configurable global parameters and continuous pipeline execution.
    """

    def __init__(self, config: dict = None, global_config: GlobalConfig = None):
        """
        Initialize the DAG executor.

        Args:
            config: Optional configuration dict with task-specific configs
            global_config: Optional global configuration with scale parameters.
                          If None, uses GlobalConfig.get_global().
        """
        self.config = config or {}
        self.global_config = global_config or GlobalConfig.get_global()

        # Set as global config for backward compatibility
        GlobalConfig.set_global(self.global_config)

        # Instantiate all tasks with global config
        self.tasks = {
            "T0": T0CollectState(self.config.get("T0", {}), self.global_config),
            "T1": T1TrafficPredict(self.config.get("T1", {}), self.global_config),
            "T2": T2LinkQualityMap(self.config.get("T2", {}), self.global_config),
            "T3": T3InterSliceBudget(self.config.get("T3", {}), self.global_config),
            "T4": T4BuildUEWeights(self.config.get("T4", {}), self.global_config),
            "T5": T5IntraSliceScheduling(self.config.get("T5", {}), self.global_config),
            "T6": T6ApplyService(self.config.get("T6", {}), self.global_config),
            "T7": T7MetricsFeedback(self.config.get("T7", {}), self.global_config),
        }

        # Compute instruction estimates based on global config
        self.instruction_estimates = compute_instruction_estimates(self.global_config)

        # Define DAG edges (task -> list of downstream tasks)
        self.edges = {
            "T0": ["T1", "T2", "T4", "T5"],
            "T1": ["T3"],
            "T2": ["T4", "T5"],
            "T3": ["T5"],
            "T4": ["T5"],
            "T5": ["T6"],
            "T6": ["T7"],
            "T7": [],
        }

        # Compute reverse edges (task -> list of upstream tasks)
        self.reverse_edges = defaultdict(list)
        for src, dsts in self.edges.items():
            for dst in dsts:
                self.reverse_edges[dst].append(src)

        # Topological order for execution
        self.execution_order = self._topological_sort()

    def _topological_sort(self) -> list:
        """
        Compute topological order of tasks.

        Returns:
            List of task names in execution order
        """
        in_degree = {task: 0 for task in self.tasks}
        for src, dsts in self.edges.items():
            for dst in dsts:
                in_degree[dst] += 1

        queue = [task for task, degree in in_degree.items() if degree == 0]
        order = []

        while queue:
            # Sort for deterministic ordering
            queue.sort()
            task = queue.pop(0)
            order.append(task)

            for downstream in self.edges[task]:
                in_degree[downstream] -= 1
                if in_degree[downstream] == 0:
                    queue.append(downstream)

        return order

    def _get_edge_data_sizes(self, task_name: str, outputs: dict) -> dict:
        """
        Calculate data sizes in bits for each incoming edge.

        Args:
            task_name: Name of the downstream task
            outputs: Dictionary of all upstream task outputs (deserialized)

        Returns:
            Dictionary mapping (source_task, dest_task) -> size in bits
        """
        edge_sizes = {}

        if task_name == "T0":
            return edge_sizes

        elif task_name == "T1":
            t0_out = outputs["T0"]
            size_bytes = (
                t0_out["Q"].nbytes +
                t0_out["cell"].nbytes +
                t0_out["slice"].nbytes +
                t0_out["features"].nbytes
            )
            edge_sizes[("T0", "T1")] = size_bytes * 8

        elif task_name == "T2":
            t0_out = outputs["T0"]
            size_bytes = (
                t0_out["CQI"].nbytes +
                t0_out["SINR"].nbytes +
                t0_out["cell"].nbytes
            )
            edge_sizes[("T0", "T2")] = size_bytes * 8

        elif task_name == "T3":
            t1_out = outputs["T1"]
            size_bytes = t1_out["D"].nbytes
            edge_sizes[("T1", "T3")] = size_bytes * 8

        elif task_name == "T4":
            t0_out = outputs["T0"]
            t2_out = outputs["T2"]
            size_t0 = (
                t0_out["Q"].nbytes +
                t0_out["slice"].nbytes +
                t0_out["features"].nbytes
            )
            size_t2 = t2_out["R"].nbytes
            edge_sizes[("T0", "T4")] = size_t0 * 8
            edge_sizes[("T2", "T4")] = size_t2 * 8

        elif task_name == "T5":
            t0_out = outputs["T0"]
            t2_out = outputs["T2"]
            t3_out = outputs["T3"]
            t4_out = outputs["T4"]
            size_t0 = (
                t0_out["Q"].nbytes +
                t0_out["cell"].nbytes +
                t0_out["slice"].nbytes
            )
            size_t2 = t2_out["R"].nbytes
            size_t3 = t3_out["B"].nbytes
            size_t4 = t4_out["W"].nbytes
            edge_sizes[("T0", "T5")] = size_t0 * 8
            edge_sizes[("T2", "T5")] = size_t2 * 8
            edge_sizes[("T3", "T5")] = size_t3 * 8
            edge_sizes[("T4", "T5")] = size_t4 * 8

        elif task_name == "T6":
            t5_out = outputs["T5"]
            size_t5 = (
                t5_out["served_bytes"].nbytes +
                t5_out["Q"].nbytes +
                t5_out["slice"].nbytes +
                t5_out["B"].nbytes
            )
            edge_sizes[("T5", "T6")] = size_t5 * 8

        elif task_name == "T7":
            t6_out = outputs["T6"]
            size_t6 = (
                t6_out["Q_after"].nbytes +
                t6_out["served"].nbytes +
                t6_out["Q_before"].nbytes +
                t6_out["slice"].nbytes +
                t6_out["B"].nbytes
            )
            edge_sizes[("T6", "T7")] = size_t6 * 8

        return edge_sizes

    def _route_inputs(self, task_name: str, outputs: dict) -> dict:
        """
        Route upstream outputs to task inputs.

        Args:
            task_name: Name of the task to route inputs to
            outputs: Dictionary of all upstream task outputs (deserialized)

        Returns:
            Serialized input dict for the task
        """
        if task_name == "T0":
            # T0 has no inputs
            return {}

        elif task_name == "T1":
            # T1 needs: Q, cell, slice, features (from T0)
            t0_out = outputs["T0"]
            input_data = {
                "Q": t0_out["Q"],
                "cell": t0_out["cell"],
                "slice": t0_out["slice"],
                "features": t0_out["features"],
            }
            return {"data": Task.serialize_dict(input_data)}

        elif task_name == "T2":
            # T2 needs: CQI, SINR, cell (from T0)
            t0_out = outputs["T0"]
            input_data = {
                "CQI": t0_out["CQI"],
                "SINR": t0_out["SINR"],
                "cell": t0_out["cell"],
            }
            return {"data": Task.serialize_dict(input_data)}

        elif task_name == "T3":
            # T3 needs: D (from T1)
            t1_out = outputs["T1"]
            input_data = {
                "D": t1_out["D"],
            }
            return {"data": Task.serialize_dict(input_data)}

        elif task_name == "T4":
            # T4 needs: Q, slice, features (from T0), R (from T2)
            t0_out = outputs["T0"]
            t2_out = outputs["T2"]
            input_data = {
                "Q": t0_out["Q"],
                "R": t2_out["R"],
                "slice": t0_out["slice"],
                "features": t0_out["features"],
            }
            return {"data": Task.serialize_dict(input_data)}

        elif task_name == "T5":
            # T5 needs: Q, cell, slice (from T0), R (from T2), W (from T4), B (from T3)
            t0_out = outputs["T0"]
            t2_out = outputs["T2"]
            t3_out = outputs["T3"]
            t4_out = outputs["T4"]
            input_data = {
                "Q": t0_out["Q"],
                "cell": t0_out["cell"],
                "slice": t0_out["slice"],
                "R": t2_out["R"],
                "W": t4_out["W"],
                "B": t3_out["B"],
            }
            return {"data": Task.serialize_dict(input_data)}

        elif task_name == "T6":
            # T6 needs: served_bytes, Q, slice, B (all passed through from T5)
            t5_out = outputs["T5"]
            input_data = {
                "Q": t5_out["Q"],
                "served_bytes": t5_out["served_bytes"],
                "slice": t5_out["slice"],
                "B": t5_out["B"],
            }
            return {"data": Task.serialize_dict(input_data)}

        elif task_name == "T7":
            # T7 needs: Q_before, Q_after, served, slice, B (all passed through from T6)
            t6_out = outputs["T6"]
            input_data = {
                "Q_before": t6_out["Q_before"],
                "Q_after": t6_out["Q_after"],
                "served": t6_out["served"],
                "B": t6_out["B"],
                "slice": t6_out["slice"],
            }
            return {"data": Task.serialize_dict(input_data)}

        else:
            raise ValueError(f"Unknown task: {task_name}")

    def run(self, loop_idx: int = 0) -> dict:
        """
        Execute the full DAG.

        Args:
            loop_idx: Current loop index (for dashboard events)

        Returns:
            {
                "outputs": dict of final outputs from each task,
                "metrics": list of metrics from each task,
                "node_weights": dict of task -> instruction count,
                "edge_weights": dict of (src, dst) -> data size in bits,
                "total_time_ms": total execution time
            }
        """
        np.random.seed(0)  # Deterministic execution

        start_time = time.perf_counter()

        # Store deserialized outputs from each task
        outputs = {}

        # Store metrics from each task
        all_metrics = []

        # Store edge weights (data sizes in bits)
        edge_weights = {}

        # Execute tasks in topological order
        for task_name in self.execution_order:
            task = self.tasks[task_name]

            # Emit task waiting event
            if DASHBOARD_AVAILABLE and dashboard_events.is_enabled:
                dashboard_events.emit(DashboardEvent.TASK_WAITING, {
                    "task": task_name,
                    "loop_idx": loop_idx,
                })

            # Calculate edge data sizes before routing
            edge_sizes = self._get_edge_data_sizes(task_name, outputs)
            edge_weights.update(edge_sizes)

            # Emit edge data events
            if DASHBOARD_AVAILABLE and dashboard_events.is_enabled:
                for (src, dst), size_bits in edge_sizes.items():
                    dashboard_events.emit(DashboardEvent.EDGE_DATA, {
                        "source": src,
                        "target": dst,
                        "size_bits": size_bits,
                        "loop_idx": loop_idx,
                    })

            # Route inputs from upstream tasks
            inputs = self._route_inputs(task_name, outputs)

            # Emit task active event
            if DASHBOARD_AVAILABLE and dashboard_events.is_enabled:
                dashboard_events.emit(DashboardEvent.TASK_ACTIVE, {
                    "task": task_name,
                    "loop_idx": loop_idx,
                })

            # Execute task
            result = task.run(inputs)

            # Store metrics
            all_metrics.append(result["metrics"])

            # Emit task complete event
            if DASHBOARD_AVAILABLE and dashboard_events.is_enabled:
                dashboard_events.emit(DashboardEvent.TASK_COMPLETE, {
                    "task": task_name,
                    "metrics": result["metrics"],
                    "loop_idx": loop_idx,
                })

            # Deserialize and store outputs for downstream tasks
            if result["outputs"]:
                outputs[task_name] = Task.deserialize_dict(result["outputs"])
            else:
                outputs[task_name] = {}

            # Emit KPI update after T7
            if task_name == "T7" and DASHBOARD_AVAILABLE and dashboard_events.is_enabled:
                t7_out = outputs.get("T7", {})
                kpi_data = {
                    "throughput": {},
                    "mean_Q": {},
                    "violations": {},
                }
                # Extract per-slice KPIs
                if "throughput_per_slice" in t7_out:
                    for slice_id, val in enumerate(t7_out["throughput_per_slice"]):
                        kpi_data["throughput"][slice_id] = float(val)
                if "mean_Q_per_slice" in t7_out:
                    for slice_id, val in enumerate(t7_out["mean_Q_per_slice"]):
                        kpi_data["mean_Q"][slice_id] = float(val)
                if "sla_violations_per_slice" in t7_out:
                    for slice_id, val in enumerate(t7_out["sla_violations_per_slice"]):
                        kpi_data["violations"][slice_id] = int(val)

                dashboard_events.emit(DashboardEvent.KPI_UPDATE, {
                    "kpi": kpi_data,
                    "loop_idx": loop_idx,
                })

        end_time = time.perf_counter()
        total_time_ms = (end_time - start_time) * 1000.0

        # Node weights are the instruction estimates
        node_weights = {task: self.instruction_estimates[task] for task in self.tasks}

        return {
            "outputs": outputs,
            "metrics": all_metrics,
            "node_weights": node_weights,
            "edge_weights": edge_weights,
            "total_time_ms": total_time_ms,
        }

    def run_loop(self, num_loops: int = 1, verbose: bool = True) -> dict:
        """
        Execute the DAG pipeline multiple times for continuous ingestion simulation.

        This method runs the full DAG pipeline multiple times, simulating a
        continuous ingestion scenario where scheduling decisions are made
        repeatedly over time.

        Args:
            num_loops: Number of pipeline iterations to execute
            verbose: Whether to print progress information

        Returns:
            {
                "loop_results": list of results from each iteration,
                "aggregate_metrics": aggregated metrics across all loops,
                "total_time_ms": total execution time across all loops
            }
        """
        loop_results = []
        total_start = time.perf_counter()

        # Track aggregate metrics
        total_compute_time = 0.0
        total_serialize_time = 0.0
        total_deserialize_time = 0.0
        total_bytes_transferred = 0

        for loop_idx in range(num_loops):
            # Emit loop start event
            if DASHBOARD_AVAILABLE and dashboard_events.is_enabled:
                dashboard_events.emit(DashboardEvent.LOOP_START, {
                    "current": loop_idx + 1,
                    "total": num_loops,
                })

            if verbose:
                print(f"\n--- Loop {loop_idx + 1}/{num_loops} ---")

            loop_start = time.perf_counter()
            result = self.run(loop_idx=loop_idx + 1)
            loop_end = time.perf_counter()
            loop_time_ms = (loop_end - loop_start) * 1000.0

            loop_results.append(result)

            # Aggregate metrics
            for m in result["metrics"]:
                total_compute_time += m["compute_time_ms"]
                total_serialize_time += m["serialize_time_ms"]
                total_deserialize_time += m["deserialize_time_ms"]
                total_bytes_transferred += m["bytes_out"]

            # Emit loop complete event
            if DASHBOARD_AVAILABLE and dashboard_events.is_enabled:
                dashboard_events.emit(DashboardEvent.LOOP_COMPLETE, {
                    "current": loop_idx + 1,
                    "total": num_loops,
                    "loop_time_ms": loop_time_ms,
                })

            if verbose:
                print(f"  Loop {loop_idx + 1} completed in {result['total_time_ms']:.2f} ms")

        total_end = time.perf_counter()
        total_time_ms = (total_end - total_start) * 1000.0

        aggregate_metrics = {
            "num_loops": num_loops,
            "total_compute_time_ms": total_compute_time,
            "total_serialize_time_ms": total_serialize_time,
            "total_deserialize_time_ms": total_deserialize_time,
            "total_bytes_transferred": total_bytes_transferred,
            "avg_loop_time_ms": total_time_ms / num_loops,
            "avg_compute_time_per_loop_ms": total_compute_time / num_loops,
        }

        return {
            "loop_results": loop_results,
            "aggregate_metrics": aggregate_metrics,
            "total_time_ms": total_time_ms,
        }

    def run_with_parallelism_info(self) -> dict:
        """
        Execute the DAG and provide parallelism analysis.

        Returns execution results plus information about which tasks
        could run in parallel (for future parallel execution).
        """
        result = self.run()

        # Compute parallel levels (tasks at same level can run in parallel)
        levels = self._compute_parallel_levels()

        result["parallel_levels"] = levels
        return result

    def _compute_parallel_levels(self) -> list:
        """
        Compute parallel execution levels.

        Returns:
            List of lists, where each inner list contains tasks
            that can execute in parallel.
        """
        # Compute longest path to each node (level)
        levels_map = {}

        for task in self.execution_order:
            if not self.reverse_edges[task]:
                levels_map[task] = 0
            else:
                max_parent_level = max(
                    levels_map[parent] for parent in self.reverse_edges[task]
                )
                levels_map[task] = max_parent_level + 1

        # Group tasks by level
        max_level = max(levels_map.values())
        levels = [[] for _ in range(max_level + 1)]
        for task, level in levels_map.items():
            levels[level].append(task)

        # Sort tasks within each level for determinism
        for level in levels:
            level.sort()

        return levels

    def save_to_json(
        self,
        result: dict,
        output_path: Union[str, Path],
        include_all_outputs: bool = False,
        loop_result: dict = None,
        seed: int = 0,
    ) -> str:
        """
        Save execution results to a JSON file.

        Args:
            result: Single execution result from run() or last result from run_loop()
            output_path: Path to save the JSON file
            include_all_outputs: If True, include all task outputs (can be large);
                               if False, only include T7 final outputs
            loop_result: Optional loop result from run_loop() for aggregate metrics
            seed: Random seed used for execution

        Returns:
            Path to the saved JSON file
        """
        output_path = Path(output_path)

        # Build JSON structure
        json_data = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "seed": seed,
            },
            "configuration": {
                "N_UE": self.global_config.N_UE,
                "N_CELL": self.global_config.N_CELL,
                "N_SLICE": self.global_config.N_SLICE,
                "N_PRB": self.global_config.N_PRB,
                "TIME_HORIZON": self.global_config.TIME_HORIZON,
                "K": self.global_config.K,
            },
            "dag_structure": {
                "edges": {src: dsts for src, dsts in self.edges.items()},
                "execution_order": self.execution_order,
                "parallel_levels": self._compute_parallel_levels(),
            },
            "node_weights": convert_to_json_serializable(result["node_weights"]),
            "edge_weights": convert_to_json_serializable(result["edge_weights"]),
            "metrics": convert_to_json_serializable(result["metrics"]),
            "total_time_ms": result["total_time_ms"],
        }

        # Add outputs
        if include_all_outputs:
            json_data["outputs"] = convert_to_json_serializable(result["outputs"])
        else:
            # Only include T7 final outputs
            json_data["outputs"] = {
                "T7": convert_to_json_serializable(result["outputs"].get("T7", {}))
            }

        # Add loop aggregate metrics if available
        if loop_result is not None:
            json_data["loop_execution"] = {
                "num_loops": loop_result["aggregate_metrics"]["num_loops"],
                "total_time_ms": loop_result["total_time_ms"],
                "aggregate_metrics": convert_to_json_serializable(
                    loop_result["aggregate_metrics"]
                ),
            }

        # Write to file
        with open(output_path, "w") as f:
            json.dump(json_data, f, indent=2)

        return str(output_path)


def save_results_to_json(
    result: dict,
    output_path: Union[str, Path],
    global_config: GlobalConfig,
    edges: dict,
    execution_order: list,
    parallel_levels: list,
    include_all_outputs: bool = False,
    loop_result: dict = None,
    seed: int = 0,
) -> str:
    """
    Standalone function to save execution results to a JSON file.

    Args:
        result: Single execution result from run() or last result from run_loop()
        output_path: Path to save the JSON file
        global_config: Global configuration object
        edges: DAG edges dictionary
        execution_order: Topological execution order
        parallel_levels: Parallel execution levels
        include_all_outputs: If True, include all task outputs (can be large);
                           if False, only include T7 final outputs
        loop_result: Optional loop result from run_loop() for aggregate metrics
        seed: Random seed used for execution

    Returns:
        Path to the saved JSON file
    """
    output_path = Path(output_path)

    # Build JSON structure
    json_data = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "seed": seed,
        },
        "configuration": {
            "N_UE": global_config.N_UE,
            "N_CELL": global_config.N_CELL,
            "N_SLICE": global_config.N_SLICE,
            "N_PRB": global_config.N_PRB,
            "TIME_HORIZON": global_config.TIME_HORIZON,
            "K": global_config.K,
        },
        "dag_structure": {
            "edges": {src: dsts for src, dsts in edges.items()},
            "execution_order": execution_order,
            "parallel_levels": parallel_levels,
        },
        "node_weights": convert_to_json_serializable(result["node_weights"]),
        "edge_weights": convert_to_json_serializable(result["edge_weights"]),
        "metrics": convert_to_json_serializable(result["metrics"]),
        "total_time_ms": result["total_time_ms"],
    }

    # Add outputs
    if include_all_outputs:
        json_data["outputs"] = convert_to_json_serializable(result["outputs"])
    else:
        # Only include T7 final outputs
        json_data["outputs"] = {
            "T7": convert_to_json_serializable(result["outputs"].get("T7", {}))
        }

    # Add loop aggregate metrics if available
    if loop_result is not None:
        json_data["loop_execution"] = {
            "num_loops": loop_result["aggregate_metrics"]["num_loops"],
            "total_time_ms": loop_result["total_time_ms"],
            "aggregate_metrics": convert_to_json_serializable(
                loop_result["aggregate_metrics"]
            ),
        }

    # Write to file
    with open(output_path, "w") as f:
        json.dump(json_data, f, indent=2)

    return str(output_path)


def format_number(n: int) -> str:
    """Format large numbers with K/M/G suffixes."""
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}G"
    elif n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    elif n >= 1_000:
        return f"{n / 1_000:.2f}K"
    else:
        return str(n)


def print_dag_weights(node_weights: dict, edge_weights: dict, edges: dict) -> None:
    """Print DAG with node weights (instructions) and edge weights (bits)."""
    print("\n" + "=" * 80)
    print("DAG WEIGHTS")
    print("=" * 80)

    # Print node weights (instructions)
    print("\nNODE WEIGHTS (Estimated Instruction Count):")
    print("-" * 50)
    print(f"{'Task':<10} {'Instructions':>20} {'Formatted':>15}")
    print("-" * 50)

    total_instructions = 0
    for task in sorted(node_weights.keys()):
        instr = node_weights[task]
        total_instructions += instr
        print(f"{task:<10} {instr:>20,} {format_number(instr):>15}")

    print("-" * 50)
    print(f"{'TOTAL':<10} {total_instructions:>20,} {format_number(total_instructions):>15}")

    # Print edge weights (data size in bits)
    print("\nEDGE WEIGHTS (Data Size in Bits):")
    print("-" * 60)
    print(f"{'Edge':<15} {'Bits':>20} {'Bytes':>15} {'Formatted':>12}")
    print("-" * 60)

    total_bits = 0
    for (src, dst) in sorted(edge_weights.keys()):
        bits = edge_weights[(src, dst)]
        total_bits += bits
        bytes_val = bits // 8
        print(f"{src} -> {dst:<6} {bits:>20,} {bytes_val:>15,} {format_number(bits):>12}")

    print("-" * 60)
    print(f"{'TOTAL':<15} {total_bits:>20,} {total_bits // 8:>15,} {format_number(total_bits):>12}")

    # Print DAG visualization with weights
    print("\nDAG VISUALIZATION:")
    print("-" * 80)
    print("""
    T0 (instructions: {t0_instr})
    │
    ├──({t0_t1} bits)──► T1 ──({t1_t3} bits)──► T3 ──┐
    │                    (instructions: {t1_instr})    │ (instr: {t3_instr})
    │                                                  │
    ├──({t0_t2} bits)──► T2 ───────────────────────────┤
    │                    (instructions: {t2_instr})    │
    │                         │                        │
    │                         ├──({t2_t4} bits)──┐     │
    │                         │                  │     │
    ├──({t0_t4} bits)─────────┼──────────────────┴──► T4
    │                         │                   (instr: {t4_instr})
    │                         │                        │
    │                         └──({t2_t5} bits)──┐     │
    │                                            │     │
    └──({t0_t5} bits)───({t3_t5} bits)───({t4_t5} bits)┴──► T5
                                                 (instructions: {t5_instr})
                                                        │
                                        ({t5_t6} bits)──► T6
                                                 (instructions: {t6_instr})
                                                        │
                                        ({t6_t7} bits)──► T7
                                                 (instructions: {t7_instr})
    """.format(
        t0_instr=format_number(node_weights["T0"]),
        t1_instr=format_number(node_weights["T1"]),
        t2_instr=format_number(node_weights["T2"]),
        t3_instr=format_number(node_weights["T3"]),
        t4_instr=format_number(node_weights["T4"]),
        t5_instr=format_number(node_weights["T5"]),
        t6_instr=format_number(node_weights["T6"]),
        t7_instr=format_number(node_weights["T7"]),
        t0_t1=format_number(edge_weights.get(("T0", "T1"), 0)),
        t0_t2=format_number(edge_weights.get(("T0", "T2"), 0)),
        t0_t4=format_number(edge_weights.get(("T0", "T4"), 0)),
        t0_t5=format_number(edge_weights.get(("T0", "T5"), 0)),
        t1_t3=format_number(edge_weights.get(("T1", "T3"), 0)),
        t2_t4=format_number(edge_weights.get(("T2", "T4"), 0)),
        t2_t5=format_number(edge_weights.get(("T2", "T5"), 0)),
        t3_t5=format_number(edge_weights.get(("T3", "T5"), 0)),
        t4_t5=format_number(edge_weights.get(("T4", "T5"), 0)),
        t5_t6=format_number(edge_weights.get(("T5", "T6"), 0)),
        t6_t7=format_number(edge_weights.get(("T6", "T7"), 0)),
    ))


def print_metrics_summary(metrics: list) -> None:
    """Print a summary of task metrics."""
    print("\n" + "=" * 80)
    print("TASK EXECUTION METRICS")
    print("=" * 80)

    header = f"{'Task':<20} {'Compute(ms)':>12} {'Serial(ms)':>12} {'Deserial(ms)':>12} {'Bytes In':>12} {'Bytes Out':>12}"
    print(header)
    print("-" * 80)

    total_compute = 0
    total_serial = 0
    total_deserial = 0
    total_bytes_in = 0
    total_bytes_out = 0

    for m in metrics:
        print(
            f"{m['task']:<20} "
            f"{m['compute_time_ms']:>12.2f} "
            f"{m['serialize_time_ms']:>12.2f} "
            f"{m['deserialize_time_ms']:>12.2f} "
            f"{m['bytes_in']:>12} "
            f"{m['bytes_out']:>12}"
        )
        total_compute += m["compute_time_ms"]
        total_serial += m["serialize_time_ms"]
        total_deserial += m["deserialize_time_ms"]
        total_bytes_in += m["bytes_in"]
        total_bytes_out += m["bytes_out"]

    print("-" * 80)
    print(
        f"{'TOTAL':<20} "
        f"{total_compute:>12.2f} "
        f"{total_serial:>12.2f} "
        f"{total_deserial:>12.2f} "
        f"{total_bytes_in:>12} "
        f"{total_bytes_out:>12}"
    )

    print("\n" + "=" * 80)
    print("TIME BREAKDOWN")
    print("=" * 80)
    total_time = total_compute + total_serial + total_deserial
    if total_time > 0:
        print(f"  Compute:       {total_compute:>10.2f} ms ({100*total_compute/total_time:>5.1f}%)")
        print(f"  Serialize:     {total_serial:>10.2f} ms ({100*total_serial/total_time:>5.1f}%)")
        print(f"  Deserialize:   {total_deserial:>10.2f} ms ({100*total_deserial/total_time:>5.1f}%)")
        print(f"  Total:         {total_time:>10.2f} ms")


def parse_args():
    """Parse command-line arguments for the DAG executor."""
    parser = argparse.ArgumentParser(
        description="RAN Scheduling Pipeline DAG Executor",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default settings (single loop)
  python dag_executor.py

  # Run 10 pipeline loops
  python dag_executor.py --loops 10

  # Custom configuration
  python dag_executor.py --n-ue 5000 --n-cell 3 --n-slice 3 --loops 5

  # Small-scale test
  python dag_executor.py --n-ue 1000 --n-cell 2 --n-slice 2 --n-prb 50 --loops 3

  # Large-scale simulation
  python dag_executor.py --n-ue 50000 --n-cell 21 --n-slice 10 --loops 20

  # Run with real-time dashboard
  python dag_executor.py --dashboard --loops 10
  # Then open http://127.0.0.1:5000 in your browser

  # Save results to JSON file
  python dag_executor.py --output results.json

  # Save results with all task outputs (not just T7)
  python dag_executor.py --output results.json --output-all

  # Run multiple loops and save aggregate results
  python dag_executor.py --loops 10 --output results.json
        """
    )

    # Global configuration parameters
    parser.add_argument(
        "--n-ue", type=int, default=10000,
        help="Number of User Equipment (default: 10000)"
    )
    parser.add_argument(
        "--n-cell", type=int, default=7,
        help="Number of cells (default: 7)"
    )
    parser.add_argument(
        "--n-slice", type=int, default=5,
        help="Number of network slices (default: 5)"
    )
    parser.add_argument(
        "--n-prb", type=int, default=275,
        help="Number of Physical Resource Blocks per cell (default: 275)"
    )
    parser.add_argument(
        "--time-horizon", type=int, default=10,
        help="Prediction time horizon in TTIs (default: 10)"
    )
    parser.add_argument(
        "--k", type=int, default=12,
        help="UE feature dimension (default: 12)"
    )

    # Execution parameters
    parser.add_argument(
        "--loops", type=int, default=1,
        help="Number of pipeline loops to execute (default: 1)"
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Random seed for reproducibility (default: 0)"
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress detailed output"
    )
    parser.add_argument(
        "--no-dag-weights", action="store_true",
        help="Skip printing DAG weights visualization"
    )

    # Dashboard arguments
    parser.add_argument(
        "--dashboard", action="store_true",
        help="Enable real-time web dashboard (requires flask, flask-socketio)"
    )
    parser.add_argument(
        "--dashboard-host", type=str, default="127.0.0.1",
        help="Dashboard server host (default: 127.0.0.1)"
    )
    parser.add_argument(
        "--dashboard-port", type=int, default=5000,
        help="Dashboard server port (default: 5000)"
    )

    # JSON output arguments
    parser.add_argument(
        "--output", "-o", type=str, default=None,
        help="Path to save results as JSON file"
    )
    parser.add_argument(
        "--output-all", action="store_true",
        help="Include all task outputs in JSON (not just T7). Warning: can be large!"
    )

    return parser.parse_args()


def print_loop_summary(loop_result: dict) -> None:
    """Print summary of a continuous pipeline loop execution."""
    agg = loop_result["aggregate_metrics"]

    print("\n" + "=" * 80)
    print("CONTINUOUS PIPELINE SUMMARY")
    print("=" * 80)

    print(f"\nTotal Loops Executed: {agg['num_loops']}")
    print(f"Total Execution Time: {loop_result['total_time_ms']:.2f} ms")
    print(f"Average Time per Loop: {agg['avg_loop_time_ms']:.2f} ms")
    print(f"\nAggregate Compute Time: {agg['total_compute_time_ms']:.2f} ms")
    print(f"Aggregate Serialize Time: {agg['total_serialize_time_ms']:.2f} ms")
    print(f"Aggregate Deserialize Time: {agg['total_deserialize_time_ms']:.2f} ms")
    print(f"Total Bytes Transferred: {agg['total_bytes_transferred']:,} bytes")
    print(f"  ({agg['total_bytes_transferred'] * 8 / 1_000_000:.2f} Mbits)")


if __name__ == "__main__":
    args = parse_args()

    # Set random seed
    np.random.seed(args.seed)

    # Create global configuration from command-line arguments
    global_config = GlobalConfig(
        n_ue=args.n_ue,
        n_cell=args.n_cell,
        n_slice=args.n_slice,
        n_prb=args.n_prb,
        time_horizon=args.time_horizon,
        k=args.k,
    )

    print("=" * 80)
    print("DAG EXECUTOR - RAN Scheduling Pipeline")
    print("=" * 80)

    # Print configuration
    print("\nConfiguration:")
    print("-" * 50)
    print(f"  N_UE (User Equipment):     {global_config.N_UE:,}")
    print(f"  N_CELL (Cells):            {global_config.N_CELL}")
    print(f"  N_SLICE (Slices):          {global_config.N_SLICE}")
    print(f"  N_PRB (PRBs per cell):     {global_config.N_PRB}")
    print(f"  TIME_HORIZON (TTIs):       {global_config.TIME_HORIZON}")
    print(f"  K (Feature dimension):     {global_config.K}")
    print(f"  Pipeline Loops:            {args.loops}")
    print(f"  Random Seed:               {args.seed}")

    # Create executor with custom configuration
    executor = DAGExecutor(global_config=global_config)

    # Start dashboard if requested
    if args.dashboard:
        if not DASHBOARD_AVAILABLE:
            print("\nError: Dashboard dependencies not installed.")
            print("Install with: pip install flask flask-socketio")
            exit(1)

        start_server(host=args.dashboard_host, port=args.dashboard_port)

        # Give time for browser to connect
        import time as time_module
        print("Waiting 2 seconds for dashboard connection...")
        time_module.sleep(2)

    if not args.quiet:
        # Print DAG structure
        print("\nDAG Structure:")
        print("-" * 50)
        for task in executor.execution_order:
            downstream = executor.edges[task]
            upstream = executor.reverse_edges[task]
            print(f"  {task}: upstream={upstream}, downstream={downstream}")

        print("\nExecution Order:", executor.execution_order)

        # Compute parallel levels
        levels = executor._compute_parallel_levels()
        print("\nParallel Levels (tasks at same level can run in parallel):")
        for i, level in enumerate(levels):
            print(f"  Level {i}: {level}")

    # Execute DAG
    print("\n" + "=" * 80)
    if args.loops > 1:
        print(f"EXECUTING CONTINUOUS PIPELINE ({args.loops} loops)...")
    else:
        print("EXECUTING DAG...")
    print("=" * 80)

    loop_result = None  # Initialize for JSON export
    if args.loops > 1:
        # Run continuous pipeline
        loop_result = executor.run_loop(num_loops=args.loops, verbose=not args.quiet)

        # Print summary
        print_loop_summary(loop_result)

        # Get the last result for detailed output
        result = loop_result["loop_results"][-1]
    else:
        # Single execution
        result = executor.run()

    if not args.quiet and not args.no_dag_weights:
        # Print DAG weights (node: instructions, edge: bits)
        print_dag_weights(result["node_weights"], result["edge_weights"], executor.edges)

    # Print execution metrics
    print_metrics_summary(result["metrics"])

    if args.loops == 1:
        print(f"\nTotal DAG execution time: {result['total_time_ms']:.2f} ms")

    # Print final outputs summary
    print("\n" + "=" * 80)
    print("FINAL OUTPUTS (T7)")
    print("=" * 80)
    t7_out = result["outputs"]["T7"]
    for key, value in t7_out.items():
        print(f"  {key}: {value}")

    # Save results to JSON if requested
    if args.output:
        output_file = executor.save_to_json(
            result=result,
            output_path=args.output,
            include_all_outputs=args.output_all,
            loop_result=loop_result,
            seed=args.seed,
        )
        print(f"\nResults saved to: {output_file}")

    print("\n=== DAG Execution Complete ===")
