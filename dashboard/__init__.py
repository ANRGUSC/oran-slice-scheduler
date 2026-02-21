"""
SliceScheduler Dashboard Package.

Provides a real-time web-based dashboard for visualizing DAG execution.
"""

from .events import DashboardEvent, dashboard_events
from .metrics_buffer import metrics_buffer
from .server import start_server, stop_server

__all__ = [
    "DashboardEvent",
    "dashboard_events",
    "metrics_buffer",
    "start_server",
    "stop_server",
]
