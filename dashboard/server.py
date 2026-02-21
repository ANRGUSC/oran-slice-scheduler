"""
Flask + SocketIO server for the real-time dashboard.

Provides web interface and WebSocket updates for DAG execution visualization.
"""

import threading
from typing import Any, Dict, Optional

from flask import Flask, jsonify, render_template
from flask_socketio import SocketIO

from .events import DashboardEvent, Event, dashboard_events
from .metrics_buffer import (
    EdgeData,
    KPIData,
    TaskMetrics,
    metrics_buffer,
)


# Flask app and SocketIO
app = Flask(__name__)
app.config["SECRET_KEY"] = "slicescheduler-dashboard-secret"
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# Server thread reference
_server_thread: Optional[threading.Thread] = None


# DAG structure for visualization
DAG_STRUCTURE = {
    "nodes": ["T0", "T1", "T2", "T3", "T4", "T5", "T6", "T7"],
    "edges": [
        {"source": "T0", "target": "T1"},
        {"source": "T0", "target": "T2"},
        {"source": "T0", "target": "T4"},
        {"source": "T0", "target": "T5"},
        {"source": "T1", "target": "T3"},
        {"source": "T2", "target": "T4"},
        {"source": "T2", "target": "T5"},
        {"source": "T3", "target": "T5"},
        {"source": "T4", "target": "T5"},
        {"source": "T5", "target": "T6"},
        {"source": "T6", "target": "T7"},
    ],
    "positions": {
        "T0": {"x": 0, "y": 2},
        "T1": {"x": 1, "y": 0},
        "T2": {"x": 1, "y": 2},
        "T3": {"x": 2, "y": 0},
        "T4": {"x": 2, "y": 2},
        "T5": {"x": 3, "y": 1},
        "T6": {"x": 4, "y": 1},
        "T7": {"x": 5, "y": 1},
    },
}


# Routes
@app.route("/")
def index():
    """Serve the main dashboard page."""
    return render_template("index.html")


@app.route("/api/dag-structure")
def get_dag_structure():
    """Return the DAG structure for visualization."""
    return jsonify(DAG_STRUCTURE)


@app.route("/api/snapshot")
def get_snapshot():
    """Return current metrics snapshot."""
    return jsonify(metrics_buffer.get_snapshot())


# SocketIO events
@socketio.on("connect")
def handle_connect():
    """Handle client connection."""
    # Send initial state
    socketio.emit("dag_structure", DAG_STRUCTURE)
    socketio.emit("snapshot", metrics_buffer.get_snapshot())


@socketio.on("request_snapshot")
def handle_snapshot_request():
    """Handle snapshot request from client."""
    socketio.emit("snapshot", metrics_buffer.get_snapshot())


def _handle_dashboard_event(event: Event) -> None:
    """Handle events from the DAG executor and emit to clients."""
    event_type = event.event_type
    data = event.data

    if event_type == DashboardEvent.TASK_WAITING:
        task = data.get("task")
        metrics_buffer.update_task_status(task, "waiting")
        socketio.emit("task_status", {"task": task, "status": "waiting"})

    elif event_type == DashboardEvent.TASK_ACTIVE:
        task = data.get("task")
        metrics_buffer.update_task_status(task, "active")
        socketio.emit("task_status", {"task": task, "status": "active"})

    elif event_type == DashboardEvent.TASK_COMPLETE:
        task = data.get("task")
        metrics = data.get("metrics", {})
        loop_idx = data.get("loop_idx", 0)

        metrics_buffer.update_task_status(task, "complete")
        metrics_buffer.add_task_metrics(TaskMetrics(
            task=task,
            compute_time_ms=metrics.get("compute_time_ms", 0),
            serialize_time_ms=metrics.get("serialize_time_ms", 0),
            deserialize_time_ms=metrics.get("deserialize_time_ms", 0),
            bytes_in=metrics.get("bytes_in", 0),
            bytes_out=metrics.get("bytes_out", 0),
            loop_idx=loop_idx,
        ))

        socketio.emit("task_complete", {
            "task": task,
            "metrics": metrics,
            "loop_idx": loop_idx,
        })

    elif event_type == DashboardEvent.EDGE_DATA:
        source = data.get("source")
        target = data.get("target")
        size_bits = data.get("size_bits", 0)
        loop_idx = data.get("loop_idx", 0)

        metrics_buffer.add_edge_data(EdgeData(
            source=source,
            target=target,
            size_bits=size_bits,
            loop_idx=loop_idx,
        ))

        socketio.emit("edge_data", {
            "source": source,
            "target": target,
            "size_bits": size_bits,
            "loop_idx": loop_idx,
        })

    elif event_type == DashboardEvent.KPI_UPDATE:
        kpi = data.get("kpi", {})
        loop_idx = data.get("loop_idx", 0)

        metrics_buffer.add_kpi(KPIData(
            throughput=kpi.get("throughput", {}),
            mean_Q=kpi.get("mean_Q", {}),
            violations=kpi.get("violations", {}),
            loop_idx=loop_idx,
        ))

        socketio.emit("kpi_update", {
            "kpi": kpi,
            "loop_idx": loop_idx,
        })

    elif event_type == DashboardEvent.LOOP_START:
        current = data.get("current", 0)
        total = data.get("total", 0)

        metrics_buffer.set_loop_info(current, total)

        # Reset task status at start of each loop
        for task in DAG_STRUCTURE["nodes"]:
            metrics_buffer.update_task_status(task, "pending")

        socketio.emit("loop_start", {
            "current": current,
            "total": total,
        })

    elif event_type == DashboardEvent.LOOP_COMPLETE:
        current = data.get("current", 0)
        total = data.get("total", 0)
        loop_time_ms = data.get("loop_time_ms", 0)

        socketio.emit("loop_complete", {
            "current": current,
            "total": total,
            "loop_time_ms": loop_time_ms,
        })


def start_server(host: str = "127.0.0.1", port: int = 5000, debug: bool = False) -> None:
    """
    Start the dashboard server in a background thread.

    Args:
        host: Host address to bind to
        port: Port to listen on
        debug: Enable Flask debug mode
    """
    global _server_thread

    # Subscribe to all dashboard events
    dashboard_events.subscribe_all(_handle_dashboard_event)
    dashboard_events.enable()

    # Reset metrics buffer
    metrics_buffer.reset()

    def run_server():
        socketio.run(app, host=host, port=port, debug=debug, use_reloader=False, allow_unsafe_werkzeug=True)

    _server_thread = threading.Thread(target=run_server, daemon=True)
    _server_thread.start()

    print(f"\n[Dashboard] Server started at http://{host}:{port}")
    print("[Dashboard] Open this URL in your browser to view the dashboard\n")


def stop_server() -> None:
    """Stop the dashboard server."""
    global _server_thread

    dashboard_events.disable()

    if _server_thread:
        _server_thread = None
