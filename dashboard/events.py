"""
Event emitter system for the dashboard.

Provides non-blocking event emission for real-time dashboard updates.
"""

import queue
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


class DashboardEvent:
    """Event type constants for dashboard updates."""

    # Task lifecycle events
    TASK_WAITING = "task_waiting"
    TASK_ACTIVE = "task_active"
    TASK_COMPLETE = "task_complete"

    # Data flow events
    EDGE_DATA = "edge_data"

    # KPI events
    KPI_UPDATE = "kpi_update"

    # Loop events
    LOOP_START = "loop_start"
    LOOP_COMPLETE = "loop_complete"


@dataclass
class Event:
    """Container for an event with its data."""

    event_type: str
    data: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = 0.0


class EventEmitter:
    """
    Thread-safe event emitter for dashboard updates.

    Events are queued and can be consumed by listeners without blocking
    the main execution thread.
    """

    def __init__(self, max_queue_size: int = 1000):
        """
        Initialize the event emitter.

        Args:
            max_queue_size: Maximum number of events to queue before dropping
        """
        self._queue: queue.Queue = queue.Queue(maxsize=max_queue_size)
        self._listeners: Dict[str, List[Callable]] = {}
        self._lock = threading.Lock()
        self._enabled = False

    def enable(self) -> None:
        """Enable event emission."""
        self._enabled = True

    def disable(self) -> None:
        """Disable event emission."""
        self._enabled = False

    @property
    def is_enabled(self) -> bool:
        """Check if event emission is enabled."""
        return self._enabled

    def emit(self, event_type: str, data: Optional[Dict[str, Any]] = None) -> bool:
        """
        Emit an event non-blocking.

        Args:
            event_type: Type of event (from DashboardEvent constants)
            data: Event data dictionary

        Returns:
            True if event was queued, False if dropped (queue full or disabled)
        """
        if not self._enabled:
            return False

        import time
        event = Event(
            event_type=event_type,
            data=data or {},
            timestamp=time.time()
        )

        try:
            self._queue.put_nowait(event)
            self._notify_listeners(event)
            return True
        except queue.Full:
            return False

    def subscribe(self, event_type: str, callback: Callable[[Event], None]) -> None:
        """
        Subscribe to events of a specific type.

        Args:
            event_type: Type of event to subscribe to
            callback: Function to call when event occurs
        """
        with self._lock:
            if event_type not in self._listeners:
                self._listeners[event_type] = []
            self._listeners[event_type].append(callback)

    def subscribe_all(self, callback: Callable[[Event], None]) -> None:
        """
        Subscribe to all events.

        Args:
            callback: Function to call when any event occurs
        """
        with self._lock:
            if "*" not in self._listeners:
                self._listeners["*"] = []
            self._listeners["*"].append(callback)

    def unsubscribe(self, event_type: str, callback: Callable[[Event], None]) -> None:
        """
        Unsubscribe from events.

        Args:
            event_type: Type of event to unsubscribe from
            callback: Function to remove
        """
        with self._lock:
            if event_type in self._listeners:
                try:
                    self._listeners[event_type].remove(callback)
                except ValueError:
                    pass

    def _notify_listeners(self, event: Event) -> None:
        """Notify all registered listeners of an event."""
        with self._lock:
            # Notify specific listeners
            for callback in self._listeners.get(event.event_type, []):
                try:
                    callback(event)
                except Exception:
                    pass  # Don't let listener errors affect main thread

            # Notify wildcard listeners
            for callback in self._listeners.get("*", []):
                try:
                    callback(event)
                except Exception:
                    pass

    def get_event(self, timeout: Optional[float] = None) -> Optional[Event]:
        """
        Get next event from queue (blocking).

        Args:
            timeout: Maximum time to wait (None for indefinite)

        Returns:
            Event or None if timeout
        """
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def clear(self) -> None:
        """Clear all queued events."""
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break


# Global event emitter instance
dashboard_events = EventEmitter()
