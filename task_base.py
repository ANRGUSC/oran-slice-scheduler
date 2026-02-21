"""
Base Task class with instrumentation, serialization, and timing hooks.

All tasks must inherit from this class and implement:
- _deserialize(inputs: dict) -> dict
- _compute(data: dict) -> dict
- _serialize(outputs: dict) -> bytes

The base class handles timing instrumentation and metrics collection.
"""

import pickle
import time
from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class GlobalConfig:
    """
    Global configuration for the RAN scheduling pipeline.

    Holds scale parameters that can be customized at runtime.
    Uses a singleton-like pattern with class-level defaults that can be
    updated via set_params() or by creating instances with custom values.
    """

    # Default values (from task_dag_spec.md)
    _defaults = {
        "N_UE": 10_000,
        "N_CELL": 7,
        "N_SLICE": 5,
        "N_PRB": 275,
        "TIME_HORIZON": 10,
        "K": 12,
    }

    # Current global values (can be modified)
    _current = None

    def __init__(
        self,
        n_ue: int = None,
        n_cell: int = None,
        n_slice: int = None,
        n_prb: int = None,
        time_horizon: int = None,
        k: int = None,
    ):
        """
        Initialize configuration with optional custom values.

        Args:
            n_ue: Number of User Equipment (default: 10,000)
            n_cell: Number of cells (default: 7)
            n_slice: Number of network slices (default: 5)
            n_prb: Number of Physical Resource Blocks per cell (default: 275)
            time_horizon: Prediction horizon in TTIs (default: 10)
            k: UE feature dimension (default: 12)
        """
        self.N_UE = n_ue if n_ue is not None else self._defaults["N_UE"]
        self.N_CELL = n_cell if n_cell is not None else self._defaults["N_CELL"]
        self.N_SLICE = n_slice if n_slice is not None else self._defaults["N_SLICE"]
        self.N_PRB = n_prb if n_prb is not None else self._defaults["N_PRB"]
        self.TIME_HORIZON = time_horizon if time_horizon is not None else self._defaults["TIME_HORIZON"]
        self.K = k if k is not None else self._defaults["K"]

    @classmethod
    def set_global(cls, config: "GlobalConfig"):
        """Set the global configuration instance."""
        cls._current = config

    @classmethod
    def get_global(cls) -> "GlobalConfig":
        """Get the current global configuration (creates default if none set)."""
        if cls._current is None:
            cls._current = cls()
        return cls._current

    @classmethod
    def reset_to_defaults(cls):
        """Reset global configuration to default values."""
        cls._current = cls()

    def to_dict(self) -> dict:
        """Return configuration as a dictionary."""
        return {
            "N_UE": self.N_UE,
            "N_CELL": self.N_CELL,
            "N_SLICE": self.N_SLICE,
            "N_PRB": self.N_PRB,
            "TIME_HORIZON": self.TIME_HORIZON,
            "K": self.K,
        }

    def __repr__(self):
        return (
            f"GlobalConfig(N_UE={self.N_UE}, N_CELL={self.N_CELL}, "
            f"N_SLICE={self.N_SLICE}, N_PRB={self.N_PRB}, "
            f"TIME_HORIZON={self.TIME_HORIZON}, K={self.K})"
        )


# For backward compatibility, expose default values as module-level constants
# These are accessed via the global config
def _get_N_UE():
    return GlobalConfig.get_global().N_UE

def _get_N_CELL():
    return GlobalConfig.get_global().N_CELL

def _get_N_SLICE():
    return GlobalConfig.get_global().N_SLICE

def _get_N_PRB():
    return GlobalConfig.get_global().N_PRB

def _get_TIME_HORIZON():
    return GlobalConfig.get_global().TIME_HORIZON

def _get_K():
    return GlobalConfig.get_global().K


# Module-level constants (for backward compatibility with existing imports)
# Note: These will use default values; for runtime configuration, use GlobalConfig
N_UE = 10_000
N_CELL = 7
N_SLICE = 5
N_PRB = 275
TIME_HORIZON = 10
K = 12


class Task(ABC):
    """
    Abstract base class for all DAG tasks.

    Subclasses must implement:
        _deserialize: Convert serialized inputs to working data structures
        _compute: Perform the actual computation
        _serialize: Convert outputs to bytes
    """

    def __init__(self, config: dict, global_config: GlobalConfig = None):
        """
        Initialize the task with configuration.

        Args:
            config: Task-specific configuration dictionary
            global_config: Global configuration with scale parameters.
                          If None, uses GlobalConfig.get_global().
        """
        self.config = config
        self.task_name = self.__class__.__name__
        self.global_config = global_config or GlobalConfig.get_global()

        # Expose global config parameters as instance attributes for convenience
        self.N_UE = self.global_config.N_UE
        self.N_CELL = self.global_config.N_CELL
        self.N_SLICE = self.global_config.N_SLICE
        self.N_PRB = self.global_config.N_PRB
        self.TIME_HORIZON = self.global_config.TIME_HORIZON
        self.K = self.global_config.K

    def run(self, inputs: dict) -> dict:
        """
        Execute the task with full instrumentation.

        Steps (in order):
        1. Deserialize inputs
        2. Perform computation
        3. Serialize outputs

        Args:
            inputs: Dictionary with serialized input data (bytes)

        Returns:
            {
                "outputs": <serialized bytes>,
                "metrics": {
                    "task": str,
                    "compute_time_ms": float,
                    "serialize_time_ms": float,
                    "deserialize_time_ms": float,
                    "bytes_in": int,
                    "bytes_out": int
                }
            }
        """
        # Measure bytes in
        bytes_in = self._count_bytes(inputs)

        # Step 1: Deserialize inputs
        t0 = time.perf_counter()
        deserialized = self._deserialize(inputs)
        t1 = time.perf_counter()
        deserialize_time_ms = (t1 - t0) * 1000.0

        # Step 2: Compute
        t0 = time.perf_counter()
        computed = self._compute(deserialized)
        t1 = time.perf_counter()
        compute_time_ms = (t1 - t0) * 1000.0

        # Step 3: Serialize outputs
        t0 = time.perf_counter()
        serialized = self._serialize(computed)
        t1 = time.perf_counter()
        serialize_time_ms = (t1 - t0) * 1000.0

        # Measure bytes out
        bytes_out = len(serialized)

        return {
            "outputs": serialized,
            "metrics": {
                "task": self.task_name,
                "compute_time_ms": compute_time_ms,
                "serialize_time_ms": serialize_time_ms,
                "deserialize_time_ms": deserialize_time_ms,
                "bytes_in": bytes_in,
                "bytes_out": bytes_out,
            },
        }

    @abstractmethod
    def _deserialize(self, inputs: dict) -> dict:
        """
        Deserialize input bytes to numpy arrays/data structures.

        Args:
            inputs: Dictionary mapping input names to serialized bytes

        Returns:
            Dictionary mapping input names to deserialized data
        """
        pass

    @abstractmethod
    def _compute(self, data: dict) -> dict:
        """
        Perform the actual task computation.

        Args:
            data: Dictionary of deserialized input data

        Returns:
            Dictionary of computed output data (not yet serialized)
        """
        pass

    @abstractmethod
    def _serialize(self, outputs: dict) -> bytes:
        """
        Serialize output data to bytes.

        Args:
            outputs: Dictionary of computed output data

        Returns:
            Serialized bytes
        """
        pass

    @staticmethod
    def _count_bytes(inputs: dict) -> int:
        """
        Count total bytes in input dictionary.

        Args:
            inputs: Dictionary with serialized data (bytes values)

        Returns:
            Total byte count
        """
        total = 0
        for key, value in inputs.items():
            if isinstance(value, bytes):
                total += len(value)
            elif isinstance(value, np.ndarray):
                total += value.nbytes
        return total

    @staticmethod
    def serialize_array(arr: np.ndarray) -> bytes:
        """
        Serialize a numpy array to bytes using pickle.

        Args:
            arr: NumPy array to serialize

        Returns:
            Serialized bytes
        """
        return pickle.dumps(arr, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def deserialize_array(data: bytes) -> np.ndarray:
        """
        Deserialize bytes to a numpy array.

        Args:
            data: Serialized bytes

        Returns:
            NumPy array
        """
        return pickle.loads(data)

    @staticmethod
    def serialize_dict(data: dict) -> bytes:
        """
        Serialize a dictionary (potentially containing numpy arrays) to bytes.

        Args:
            data: Dictionary to serialize

        Returns:
            Serialized bytes
        """
        return pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def deserialize_dict(data: bytes) -> dict:
        """
        Deserialize bytes to a dictionary.

        Args:
            data: Serialized bytes

        Returns:
            Dictionary
        """
        return pickle.loads(data)


if __name__ == "__main__":
    # Test harness for base class utilities
    np.random.seed(0)

    print("=== Task Base Class Test Harness ===\n")

    # Test GlobalConfig
    print("Testing GlobalConfig...")

    # Test default config
    default_config = GlobalConfig()
    print(f"  Default config: {default_config}")

    # Test custom config
    custom_config = GlobalConfig(n_ue=5000, n_cell=3, n_slice=3)
    print(f"  Custom config: {custom_config}")

    # Test global config management
    GlobalConfig.set_global(custom_config)
    assert GlobalConfig.get_global().N_UE == 5000
    print(f"  Global config (after set): {GlobalConfig.get_global()}")

    GlobalConfig.reset_to_defaults()
    assert GlobalConfig.get_global().N_UE == 10_000
    print(f"  Global config (after reset): {GlobalConfig.get_global()}")

    # Test serialization utilities
    print("\nTesting serialization utilities...")
    cfg = GlobalConfig.get_global()

    # Test array serialization
    test_arr = np.random.randn(cfg.N_UE, cfg.K).astype(np.float32)
    serialized = Task.serialize_array(test_arr)
    deserialized = Task.deserialize_array(serialized)
    assert np.array_equal(test_arr, deserialized), "Array serialization failed"
    print(f"  Array serialization: {test_arr.nbytes} bytes -> {len(serialized)} bytes")

    # Test dict serialization
    test_dict = {
        "Q": np.random.randn(cfg.N_UE).astype(np.float32),
        "CQI": np.random.randint(0, 16, cfg.N_UE).astype(np.int8),
        "cell": np.random.randint(0, cfg.N_CELL, cfg.N_UE).astype(np.int16),
    }
    serialized = Task.serialize_dict(test_dict)
    deserialized = Task.deserialize_dict(serialized)
    for key in test_dict:
        assert np.array_equal(test_dict[key], deserialized[key]), f"Dict serialization failed for {key}"
    print(f"  Dict serialization: OK ({len(serialized)} bytes)")

    # Test byte counting
    inputs = {
        "a": Task.serialize_array(np.zeros(1000, dtype=np.float32)),
        "b": Task.serialize_array(np.zeros(500, dtype=np.float32)),
    }
    byte_count = Task._count_bytes(inputs)
    print(f"  Byte counting: {byte_count} bytes total")

    print("\n=== Global Parameters (Default) ===")
    print(f"  N_UE = {cfg.N_UE}")
    print(f"  N_CELL = {cfg.N_CELL}")
    print(f"  N_SLICE = {cfg.N_SLICE}")
    print(f"  N_PRB = {cfg.N_PRB}")
    print(f"  TIME_HORIZON = {cfg.TIME_HORIZON}")
    print(f"  K = {cfg.K}")

    print("\n=== All tests passed ===")
