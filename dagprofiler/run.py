"""
Run dagprofiler on the O-RAN slice scheduler DAG and save the profile.

Usage:
    # From project root
    python dagprofiler/run.py

    # With custom parameters
    python dagprofiler/run.py --n-ue 5000 --n-cell 3 --n-slice 3

    # Specify output file
    python dagprofiler/run.py --output dagprofiler/output/profile.json

    # Change random seed
    python dagprofiler/run.py --seed 0

Output:
    dagprofiler/output/profile.json  (default)

Profile JSON contains:
    - metadata      : timestamp, seed, hostname, dagprofiler version
    - configuration : N_UE, N_CELL, N_SLICE, N_PRB, TIME_HORIZON, K
    - dag_structure : nodes, edges, execution order
    - node_weights  : estimated instruction count per task
    - edge_weights  : data transfer size in bits per edge
    - execution_metrics : per-task compute/serialize/deserialize times and bytes
    - total_time_ms : end-to-end DAG execution time
"""

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path (needed when run from dagprofiler/ subdirectory)
_PROJECT_ROOT = Path(__file__).parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dagprofiler import Config, DAG

from tasks import (
    T0CollectState,
    T1TrafficPredict,
    T2LinkQualityMap,
    T3InterSliceBudget,
    T4BuildUEWeights,
    T5IntraSliceScheduling,
    T6ApplyService,
    T7MetricsFeedback,
)

# DAG edges mirror dag_executor.py:
#   T0 → {T1, T2, T4, T5}
#   T1 → T3
#   T2 → {T4, T5}
#   T3 → T5
#   T4 → T5
#   T5 → T6 → T7
_EDGES = [
    ("T0", "T1"),
    ("T0", "T2"),
    ("T0", "T4"),
    ("T0", "T5"),
    ("T1", "T3"),
    ("T2", "T4"),
    ("T2", "T5"),
    ("T3", "T5"),
    ("T4", "T5"),
    ("T5", "T6"),
    ("T6", "T7"),
]


def build_dag(cfg: Config) -> DAG:
    """Construct the slice scheduler DAG with dagprofiler task wrappers."""
    return DAG(
        tasks={
            "T0": T0CollectState(),
            "T1": T1TrafficPredict(),
            "T2": T2LinkQualityMap(),
            "T3": T3InterSliceBudget(),
            "T4": T4BuildUEWeights(),
            "T5": T5IntraSliceScheduling(),
            "T6": T6ApplyService(),
            "T7": T7MetricsFeedback(),
        },
        edges=_EDGES,
        config=cfg,
    )


def format_number(n: int) -> str:
    """Format large integers with K/M/G suffixes."""
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}G"
    elif n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    elif n >= 1_000:
        return f"{n / 1_000:.2f}K"
    return str(n)


def print_profile_summary(profile) -> None:
    """Print a concise summary of node/edge weights and execution times."""
    m = profile.metrics

    print("\n" + "=" * 70)
    print("NODE WEIGHTS  (estimated instruction count)")
    print("-" * 70)
    print(f"{'Task':<8}  {'Instructions':>20}  {'Formatted':>10}")
    print("-" * 70)
    total_instr = 0
    for task in profile.dag_structure["execution_order"]:
        w = m.node_weights.get(task, 0)
        total_instr += w
        print(f"{task:<8}  {w:>20,}  {format_number(w):>10}")
    print("-" * 70)
    print(f"{'TOTAL':<8}  {total_instr:>20,}  {format_number(total_instr):>10}")

    print("\n" + "=" * 70)
    print("EDGE WEIGHTS  (data transfer in bits)")
    print("-" * 70)
    print(f"{'Edge':<14}  {'Bits':>18}  {'Bytes':>12}  {'Formatted':>10}")
    print("-" * 70)
    total_bits = 0
    for edge_key, bits in sorted(m.edge_weights.items()):
        total_bits += bits
        print(f"{edge_key:<14}  {bits:>18,}  {bits // 8:>12,}  {format_number(bits):>10}")
    print("-" * 70)
    print(f"{'TOTAL':<14}  {total_bits:>18,}  {total_bits // 8:>12,}  {format_number(total_bits):>10}")

    print("\n" + "=" * 70)
    print("EXECUTION METRICS  (per task)")
    print("-" * 70)
    header = f"{'Task':<8}  {'Compute(ms)':>12}  {'Serial(ms)':>11}  {'Deserial(ms)':>13}  {'BytesOut':>10}"
    print(header)
    print("-" * 70)
    for tm in m.task_metrics:
        print(
            f"{tm.task:<8}  {tm.compute_time_ms:>12.3f}  "
            f"{tm.serialize_time_ms:>11.3f}  {tm.deserialize_time_ms:>13.3f}  "
            f"{tm.bytes_out:>10,}"
        )
    print("-" * 70)
    print(f"\nTotal DAG execution time: {m.total_time_ms:.2f} ms")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run dagprofiler on the O-RAN slice scheduler DAG.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python dagprofiler/run.py
  python dagprofiler/run.py --n-ue 5000 --n-cell 3 --n-slice 3
  python dagprofiler/run.py --output dagprofiler/output/my_profile.json --seed 1
        """,
    )
    parser.add_argument("--n-ue", type=int, default=10_000,
                        help="Number of User Equipment (default: 10000)")
    parser.add_argument("--n-cell", type=int, default=7,
                        help="Number of cells (default: 7)")
    parser.add_argument("--n-slice", type=int, default=5,
                        help="Number of network slices (default: 5)")
    parser.add_argument("--n-prb", type=int, default=275,
                        help="Number of PRBs per cell (default: 275)")
    parser.add_argument("--time-horizon", type=int, default=10,
                        help="Prediction time horizon in TTIs (default: 10)")
    parser.add_argument("--k", type=int, default=12,
                        help="UE feature dimension (default: 12)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=str(Path(__file__).parent / "output" / "profile.json"),
        help="Output JSON path (default: dagprofiler/output/profile.json)",
    )
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress summary output")
    return parser.parse_args()


def main():
    args = parse_args()

    cfg = Config(
        N_UE=args.n_ue,
        N_CELL=args.n_cell,
        N_SLICE=args.n_slice,
        N_PRB=args.n_prb,
        TIME_HORIZON=args.time_horizon,
        K=args.k,
    )

    if not args.quiet:
        print("=" * 70)
        print("dagprofiler — O-RAN Slice Scheduler")
        print("=" * 70)
        print(f"  N_UE={cfg.N_UE:,}  N_CELL={cfg.N_CELL}  N_SLICE={cfg.N_SLICE}"
              f"  N_PRB={cfg.N_PRB}  TIME_HORIZON={cfg.TIME_HORIZON}  K={cfg.K}")
        print(f"  seed={args.seed}  output={args.output}")
        print("\nBuilding DAG...")

    dag = build_dag(cfg)

    if not args.quiet:
        print(f"  Execution order: {dag.execution_order}")
        print("\nRunning DAG...")

    profile = dag.run(seed=args.seed)

    # Save profile
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    profile.save(output_path)

    if not args.quiet:
        print_profile_summary(profile)
        print(f"\nProfile saved to: {output_path}")

    return profile


if __name__ == "__main__":
    main()
