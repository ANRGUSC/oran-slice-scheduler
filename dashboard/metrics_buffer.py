"""
Thread-safe metrics buffer for real-time dashboard data.

Stores task metrics, edge data, and KPIs with bounded history.
"""

import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class TaskMetrics:
    """Metrics for a single task execution."""

    task: str
    compute_time_ms: float
    serialize_time_ms: float
    deserialize_time_ms: float
    bytes_in: int
    bytes_out: int
    loop_idx: int = 0


@dataclass
class EdgeData:
    """Data transferred on a DAG edge."""

    source: str
    target: str
    size_bits: int
    loop_idx: int = 0


@dataclass
class KPIData:
    """KPI data from T7."""

    throughput: Dict[int, float]  # slice -> throughput
    mean_Q: Dict[int, float]      # slice -> mean queue
    violations: Dict[int, int]    # slice -> violation count
    loop_idx: int = 0


class MetricsBuffer:
    """
    Thread-safe buffer for storing metrics history.

    Uses bounded deques to limit memory usage.
    """

    def __init__(self, max_history: int = 100):
        """
        Initialize the metrics buffer.

        Args:
            max_history: Maximum number of entries to keep per metric type
        """
        self._lock = threading.RLock()
        self._max_history = max_history

        # Task status: task_name -> status string
        self._task_status: Dict[str, str] = {}

        # Task metrics history: task_name -> deque of TaskMetrics
        self._task_metrics: Dict[str, deque] = {}

        # Edge data history: (source, target) -> deque of EdgeData
        self._edge_data: Dict[tuple, deque] = {}

        # KPI history: deque of KPIData
        self._kpi_history: deque = deque(maxlen=max_history)

        # Loop tracking
        self._current_loop: int = 0
        self._total_loops: int = 0

        # Aggregate statistics
        self._total_compute_time: float = 0.0
        self._total_bytes_transferred: int = 0
        self._task_count: int = 0

    def set_loop_info(self, current: int, total: int) -> None:
        """Update loop progress information."""
        with self._lock:
            self._current_loop = current
            self._total_loops = total

    def get_loop_info(self) -> Dict[str, int]:
        """Get current loop progress."""
        with self._lock:
            return {
                "current": self._current_loop,
                "total": self._total_loops
            }

    def update_task_status(self, task: str, status: str) -> None:
        """Update the status of a task."""
        with self._lock:
            self._task_status[task] = status

    def get_task_status(self, task: str) -> Optional[str]:
        """Get the current status of a task."""
        with self._lock:
            return self._task_status.get(task)

    def get_all_task_status(self) -> Dict[str, str]:
        """Get status of all tasks."""
        with self._lock:
            return dict(self._task_status)

    def add_task_metrics(self, metrics: TaskMetrics) -> None:
        """Add metrics for a task execution."""
        with self._lock:
            if metrics.task not in self._task_metrics:
                self._task_metrics[metrics.task] = deque(maxlen=self._max_history)
            self._task_metrics[metrics.task].append(metrics)

            # Update aggregates
            self._total_compute_time += metrics.compute_time_ms
            self._total_bytes_transferred += metrics.bytes_out
            self._task_count += 1

    def get_task_metrics(self, task: str, limit: Optional[int] = None) -> List[TaskMetrics]:
        """Get metrics history for a task."""
        with self._lock:
            if task not in self._task_metrics:
                return []
            history = list(self._task_metrics[task])
            if limit:
                history = history[-limit:]
            return history

    def get_latest_task_metrics(self) -> Dict[str, TaskMetrics]:
        """Get the most recent metrics for each task."""
        with self._lock:
            result = {}
            for task, history in self._task_metrics.items():
                if history:
                    result[task] = history[-1]
            return result

    def add_edge_data(self, edge: EdgeData) -> None:
        """Add data for an edge transfer."""
        with self._lock:
            key = (edge.source, edge.target)
            if key not in self._edge_data:
                self._edge_data[key] = deque(maxlen=self._max_history)
            self._edge_data[key].append(edge)

    def get_edge_data(self, source: str, target: str, limit: Optional[int] = None) -> List[EdgeData]:
        """Get data history for an edge."""
        with self._lock:
            key = (source, target)
            if key not in self._edge_data:
                return []
            history = list(self._edge_data[key])
            if limit:
                history = history[-limit:]
            return history

    def get_latest_edge_data(self) -> Dict[tuple, EdgeData]:
        """Get the most recent data for each edge."""
        with self._lock:
            result = {}
            for key, history in self._edge_data.items():
                if history:
                    result[key] = history[-1]
            return result

    def add_kpi(self, kpi: KPIData) -> None:
        """Add KPI data from T7."""
        with self._lock:
            self._kpi_history.append(kpi)

    def get_kpi_history(self, limit: Optional[int] = None) -> List[KPIData]:
        """Get KPI history."""
        with self._lock:
            history = list(self._kpi_history)
            if limit:
                history = history[-limit:]
            return history

    def get_aggregate_stats(self) -> Dict[str, Any]:
        """Get aggregate statistics."""
        with self._lock:
            return {
                "total_compute_time_ms": self._total_compute_time,
                "total_bytes_transferred": self._total_bytes_transferred,
                "total_task_executions": self._task_count,
                "avg_compute_time_ms": (
                    self._total_compute_time / self._task_count
                    if self._task_count > 0 else 0
                ),
            }

    def get_snapshot(self) -> Dict[str, Any]:
        """Get a complete snapshot of current state."""
        with self._lock:
            return {
                "loop_info": self.get_loop_info(),
                "task_status": dict(self._task_status),
                "latest_metrics": {
                    task: {
                        "compute_time_ms": m.compute_time_ms,
                        "bytes_in": m.bytes_in,
                        "bytes_out": m.bytes_out,
                    }
                    for task, m in self.get_latest_task_metrics().items()
                },
                "latest_edges": {
                    f"{k[0]}->{k[1]}": e.size_bits
                    for k, e in self.get_latest_edge_data().items()
                },
                "kpi_history": [
                    {
                        "loop_idx": kpi.loop_idx,
                        "throughput": kpi.throughput,
                        "mean_Q": kpi.mean_Q,
                        "violations": kpi.violations,
                    }
                    for kpi in list(self._kpi_history)
                ],
                "aggregate_stats": self.get_aggregate_stats(),
            }

    def reset(self) -> None:
        """Reset all metrics."""
        with self._lock:
            self._task_status.clear()
            self._task_metrics.clear()
            self._edge_data.clear()
            self._kpi_history.clear()
            self._current_loop = 0
            self._total_loops = 0
            self._total_compute_time = 0.0
            self._total_bytes_transferred = 0
            self._task_count = 0


# Global metrics buffer instance
metrics_buffer = MetricsBuffer()
