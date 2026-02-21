# SliceScheduler

A profiling-oriented simulator of a RAN-style scheduling pipeline implemented as a directed acyclic graph (DAG) of tasks. Designed to measure **compute time vs. communication time** across interdependent scheduling operations.

## Architecture

The TaskDAG models a 5G RAN (Radio Access Network) scheduling pipeline with 8 tasks (T0-T7) organized in a directed acyclic graph:

```
                                    ┌─────────────────────────────────────────────────┐
                                    │                                                 │
    ┌───────┐                       │                                                 ▼
    │  T0   │──────────────────────►│◄────────────────────────────────────────────►┌─────┐
    │Collect│                       │                                              │ T5  │
    │ State │───┐                   │         ┌───────┐         ┌───────┐          │Intra│
    └───────┘   │                   │    ┌───►│  T3   │────────►│       │          │Slice│
        │       │   ┌───────┐       │    │    │Budget │         │       │          │Sched│
        │       └──►│  T1   │───────┼────┘    │ Alloc │         │       │──────────┴─────┘
        │           │Traffic│       │         └───────┘         │       │              │
        │           │Predict│       │                           │       │              │
        │           └───────┘       │                           │       │              ▼
        │                           │                           │       │          ┌───────┐
        │           ┌───────┐       │         ┌───────┐         │       │          │  T6   │
        └──────────►│  T2   │───────┼────────►│  T4   │────────►│       │          │Apply &│
                    │ Link  │       │         │  UE   │         │       │          │Simulate
                    │Quality│───────┘         │Weights│         │       │          └───────┘
                    └───────┘                 └───────┘         │       │              │
                                                                │       │              ▼
                                                                │       │          ┌───────┐
                                                                │       │◄─────────│  T7   │
                                                                │       │          │Metrics│
                                                                └───────┘          └───────┘
```

### DAG Edge Definitions

```
T0 ──► {T1, T2, T4, T5}
T1 ──► T3
T2 ──► {T4, T5}
T3 ──► T5
T4 ──► T5
T5 ──► T6 ──► T7
```

### Parallel Execution Levels

Tasks at the same level can execute in parallel:

| Level | Tasks |
|-------|-------|
| 0 | T0 |
| 1 | T1, T2 |
| 2 | T3, T4 |
| 3 | T5 |
| 4 | T6 |
| 5 | T7 |

## Tasks Overview

### Global Scale Parameters

All scale parameters are **configurable** via command-line arguments or programmatically through `GlobalConfig`:

```python
N_UE = 10,000        # Number of user equipments (--n-ue)
N_CELL = 7           # Number of cells (--n-cell)
N_SLICE = 5          # Number of network slices (--n-slice)
N_PRB = 275          # PRBs (Physical Resource Blocks) per cell (--n-prb)
TIME_HORIZON = 10    # Prediction horizon (TTIs) (--time-horizon)
K = 12               # UE feature dimension (--k)
```

See [Command-Line Interface](#command-line-interface) for details on customizing these parameters.

### Task Descriptions

| Task | Name | Description | Inputs | Outputs |
|------|------|-------------|--------|---------|
| **T0** | Collect State | Synthetic UE state generation with queue normalization, CQI→SINR mapping, and feature expansion | None | Q, CQI, SINR, cell, slice, features |
| **T1** | Traffic Predict | Traffic demand prediction using queue aggregation, AR model, and Monte-Carlo variance estimation | Q, cell, slice, features | D, variance |
| **T2** | Link Quality Map | Achievable rate calculation with CQI→MCS lookup and Rayleigh fading simulation | CQI, SINR, cell | R, confidence |
| **T3** | Inter-Slice Budget | PRB budget allocation across slices using iterative dual ascent optimization | D | B, dual_vars |
| **T4** | Build UE Weights | UE scheduling weight computation with proportional fair utility | Q, R, slice, features | W, slice_norm |
| **T5** | Intra-Slice Scheduling | PRB-to-UE assignment using weighted proportional fair algorithm | Q, cell, slice, R, W, B | assignments, served_bytes |
| **T6** | Apply Service | Queue dynamics simulation with service drain and stochastic arrivals | Q, served_bytes | Q_after, served |
| **T7** | Metrics & Feedback | KPI aggregation including throughput, queue stats, and SLA violation detection | Q_before, Q_after, served, B, slice | throughput, mean_Q, violations |

### Data Types

| Array | Type | Shape |
|-------|------|-------|
| Q (queue) | float32 | [N_UE] |
| CQI | int8 | [N_UE] |
| SINR | float32 | [N_UE] |
| cell | int16 | [N_UE] |
| slice | int8 | [N_UE] |
| features | float32 | [N_UE, K] |
| D (demand) | float32 | [N_CELL, N_SLICE, TIME_HORIZON] |
| R (rate) | float32 | [N_UE] |
| B (budget) | float32 | [N_CELL, N_SLICE] |
| W (weights) | float32 | [N_UE] |
| assignments | int32 | [N_CELL, N_PRB] |

## Installation

### Requirements

- Python 3.8+
- NumPy

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/SliceScheduler.git
cd SliceScheduler
```

2. Create a virtual environment (optional but recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install numpy
```

## Running the Tasks

### Run the Full DAG

Execute all tasks in dependency order with full instrumentation:

```bash
python dag_executor.py
```

### Command-Line Interface

The DAG executor supports extensive customization through command-line arguments:

```bash
python dag_executor.py --help
```

#### Available Options

| Option | Default | Description |
|--------|---------|-------------|
| `--n-ue` | 10000 | Number of User Equipment |
| `--n-cell` | 7 | Number of cells |
| `--n-slice` | 5 | Number of network slices |
| `--n-prb` | 275 | Physical Resource Blocks per cell |
| `--time-horizon` | 10 | Prediction horizon in TTIs |
| `--k` | 12 | UE feature dimension |
| `--loops` | 1 | Number of pipeline iterations |
| `--seed` | 0 | Random seed for reproducibility |
| `--quiet` | false | Suppress detailed output |
| `--no-dag-weights` | false | Skip DAG weights visualization |
| `--dashboard` | false | Enable real-time web dashboard |
| `--dashboard-host` | 127.0.0.1 | Dashboard server host |
| `--dashboard-port` | 5000 | Dashboard server port |

#### Example Commands

```bash
# Run with default settings (single loop)
python dag_executor.py

# Run 10 pipeline loops (continuous ingestion simulation)
python dag_executor.py --loops 10

# Custom configuration
python dag_executor.py --n-ue 5000 --n-cell 3 --n-slice 3 --loops 5

# Small-scale test for quick iteration
python dag_executor.py --n-ue 1000 --n-cell 2 --n-slice 2 --n-prb 50 --loops 3

# Large-scale simulation
python dag_executor.py --n-ue 50000 --n-cell 21 --n-slice 10 --loops 20

# Quiet mode for scripting
python dag_executor.py --loops 100 --quiet
```

### Continuous Pipeline Mode

The `--loops` option enables continuous ingestion pipeline simulation, where the full DAG is executed multiple times to simulate repeated scheduling decisions over time:

```bash
python dag_executor.py --loops 10
```

This produces aggregate metrics including:
- Total execution time across all loops
- Average time per loop
- Total bytes transferred
- Aggregate compute/serialize/deserialize times

### Real-Time Dashboard

SliceScheduler includes an optional real-time web dashboard for visualizing pipeline execution:

```bash
# Install dashboard dependencies
pip install -r requirements-dashboard.txt
# Or: pip install flask flask-socketio

# Run with dashboard enabled
python dag_executor.py --dashboard --loops 10

# Then open http://127.0.0.1:5000 in your browser
```

The dashboard provides:
- **Pipeline Progress**: Loop progress bar and execution statistics
- **Task DAG**: Interactive visualization with nodes colored by status (pending/waiting/active/complete)
- **Task Metrics**: Real-time charts for compute time and data I/O per task
- **Edge Data Flow**: Visualization of data transferred between tasks
- **KPI Charts**: Per-slice throughput, mean queue length, and SLA violations over time
- **Summary Statistics**: Aggregate metrics including total compute time and data transferred

Dashboard options:
```bash
# Custom host/port
python dag_executor.py --dashboard --dashboard-host 0.0.0.0 --dashboard-port 8080 --loops 10
```

### Programmatic Configuration

You can also configure the pipeline programmatically:

```python
from dag_executor import DAGExecutor, GlobalConfig

# Create custom configuration
config = GlobalConfig(
    n_ue=5000,
    n_cell=3,
    n_slice=3,
    n_prb=100,
    time_horizon=5,
    k=8
)

# Create executor with custom config
executor = DAGExecutor(global_config=config)

# Single execution
result = executor.run()

# Or continuous pipeline (10 iterations)
loop_result = executor.run_loop(num_loops=10, verbose=True)
```

### Run Individual Tasks

Each task includes a standalone test harness:

```bash
python task_t0.py  # Collect State
python task_t1.py  # Traffic Predict
python task_t2.py  # Link Quality Map
python task_t3.py  # Inter-Slice Budget
python task_t4.py  # Build UE Weights
python task_t5.py  # Intra-Slice Scheduling
python task_t6.py  # Apply Service
python task_t7.py  # Metrics & Feedback
```

## Example Output

### Single Run (Default)

Running `python dag_executor.py` produces:

```
================================================================================
DAG EXECUTOR - RAN Scheduling Pipeline
================================================================================

Configuration:
--------------------------------------------------
  N_UE (User Equipment):     10,000
  N_CELL (Cells):            7
  N_SLICE (Slices):          5
  N_PRB (PRBs per cell):     275
  TIME_HORIZON (TTIs):       10
  K (Feature dimension):     12
  Pipeline Loops:            1
  Random Seed:               0

DAG Structure:
--------------------------------------------------
  T0: upstream=[], downstream=['T1', 'T2', 'T4', 'T5']
  T1: upstream=['T0'], downstream=['T3']
  ...

================================================================================
TASK EXECUTION METRICS
================================================================================
Task                  Compute(ms)   Serial(ms) Deserial(ms)     Bytes In    Bytes Out
--------------------------------------------------------------------------------
T0CollectState               6.62         0.20         0.00            0       600395
T1TrafficPredict            45.31         0.05         0.07       550330         1717
T2LinkQualityMap           293.34         0.06         0.01        70283        80184
T3InterSliceBudget          11.28         0.06         0.01         1538          456
T4BuildUEWeights            86.33         0.05         0.05       570327        40194
T5IntraSliceScheduling     415.60         0.05         0.02       150624        47923
T6ApplyService              74.36         0.06         0.01        80220        80186
T7MetricsFeedback           22.07         0.03         0.02       130532          310
--------------------------------------------------------------------------------
TOTAL                      954.91         0.56         0.19      1553854       851365

================================================================================
TIME BREAKDOWN
================================================================================
  Compute:           954.91 ms ( 99.9%)
  Serialize:           0.56 ms (  0.1%)
  Deserialize:         0.19 ms (  0.0%)
  Total:             955.67 ms

================================================================================
FINAL OUTPUTS (T7)
================================================================================
  throughput: [2687.43 2583.80 2625.26 2708.16 2694.34]
  mean_Q: [55.86 55.78 55.60 54.92 54.32]
  violations: [294 248 200 152 105]

=== DAG Execution Complete ===
```

### Continuous Pipeline Mode

Running `python dag_executor.py --n-ue 1000 --n-cell 2 --n-slice 2 --loops 5 --quiet` produces:

```
================================================================================
DAG EXECUTOR - RAN Scheduling Pipeline
================================================================================

Configuration:
--------------------------------------------------
  N_UE (User Equipment):     1,000
  N_CELL (Cells):            2
  N_SLICE (Slices):          2
  N_PRB (PRBs per cell):     275
  TIME_HORIZON (TTIs):       10
  K (Feature dimension):     12
  Pipeline Loops:            5
  Random Seed:               0

================================================================================
EXECUTING CONTINUOUS PIPELINE (5 loops)...
================================================================================

================================================================================
CONTINUOUS PIPELINE SUMMARY
================================================================================

Total Loops Executed: 5
Total Execution Time: 742.15 ms
Average Time per Loop: 148.43 ms

Aggregate Compute Time: 738.21 ms
Aggregate Serialize Time: 1.42 ms
Aggregate Deserialize Time: 0.39 ms
Total Bytes Transferred: 440,845 bytes
  (3.53 Mbits)

================================================================================
TASK EXECUTION METRICS
================================================================================
...

================================================================================
FINAL OUTPUTS (T7)
================================================================================
  throughput: [1892.95 1906.77]
  mean_Q: [52.37 51.82]
  violations: [56 43]

=== DAG Execution Complete ===
```

### Output Interpretation

- **Node Weights**: Estimated instruction count per task based on algorithmic complexity
- **Edge Weights**: Data transferred between tasks in bits (computed from array sizes)
- **Execution Metrics**: Actual timing measurements for compute, serialization, and deserialization
- **Final Outputs**: Per-slice KPIs including throughput, mean queue length, and SLA violations

## dagprofiler Integration

This project has been profiled using [dagprofiler](https://pypi.org/project/dagprofiler/), a standard framework for authoring profiler-compatible DAG tasks with automatic compute and communication profiling.

The `dagprofiler/` folder contains:

- **`dagprofiler/tasks.py`** — Input: dagprofiler-compatible wrappers for T0–T7. Each class declares its I/O schema (`inputs`, `outputs`, `config_deps`) and a `compute()` method that bridges to the original task implementation. Field routing between tasks is handled automatically by dagprofiler.
- **`dagprofiler/run.py`** — Entry point to run the profiler and regenerate the profile.
- **`dagprofiler/output/profile.json`** — Output: the resulting profile JSON containing node weights (estimated instruction counts), edge weights (data transfer sizes in bits), and per-task execution metrics.

### Regenerating the Profile

```bash
pip install dagprofiler

# Default configuration
python dagprofiler/run.py

# Custom configuration
python dagprofiler/run.py --n-ue 5000 --n-cell 3 --n-slice 3 --n-prb 100

# Custom output path
python dagprofiler/run.py --output dagprofiler/output/profile.json --seed 42
```

## Project Structure

```
SliceScheduler/
├── task_dag_spec.md          # Specification document (source of truth)
├── task_base.py              # Base Task class with instrumentation + GlobalConfig
├── task_t0.py                # T0: Collect State
├── task_t1.py                # T1: Traffic Predict
├── task_t2.py                # T2: Link Quality Map
├── task_t3.py                # T3: Inter-Slice Budget Allocation
├── task_t4.py                # T4: Build UE Weights
├── task_t5.py                # T5: Intra-Slice Scheduling
├── task_t6.py                # T6: Apply and Simulate Service
├── task_t7.py                # T7: Metrics and Feedback
├── dag_executor.py           # DAG orchestration, CLI, and continuous pipeline
├── dagprofiler/              # dagprofiler integration
│   ├── tasks.py              # dagprofiler-compatible task wrappers (T0–T7)
│   ├── run.py                # Entry point: runs dagprofiler and saves profile
│   └── output/
│       └── profile.json      # Profiler output (node/edge weights, metrics)
├── requirements-dashboard.txt # Dashboard dependencies
├── dashboard/                # Real-time web dashboard (optional)
│   ├── __init__.py           # Package exports
│   ├── events.py             # Event emitter system
│   ├── metrics_buffer.py     # Thread-safe metrics storage
│   ├── server.py             # Flask + SocketIO server
│   ├── templates/
│   │   └── index.html        # Dashboard HTML template
│   └── static/
│       ├── css/
│       │   └── dashboard.css # Dark theme styling
│       └── js/
│           ├── main.js       # Entry point
│           ├── socket_handler.js  # WebSocket handling
│           ├── dag_viz.js    # DAG visualization
│           └── charts.js     # Plotly charts
└── README.md                 # This file
```

### Key Components

- **`GlobalConfig`** (in `task_base.py`): Configurable scale parameters that can be set via CLI or programmatically
- **`DAGExecutor`** (in `dag_executor.py`): Main orchestrator with `run()` for single execution and `run_loop()` for continuous pipeline
- **`Task`** (in `task_base.py`): Abstract base class providing instrumentation and serialization utilities

## License

MIT License
