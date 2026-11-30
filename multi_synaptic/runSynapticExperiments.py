"""Run ANN-MSCN and SNN-MSCN over the EWC condition grid and a mask-density sweep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from baseline.runBaselineExperiments import summarize_model_results
from multi_synaptic.annSynaptic import run_experiment as run_ann_mscn
from multi_synaptic.snnSynaptic import run_experiment as run_snn_mscn

# Random seeds; keep the same as the EWC/baseline seeds you compare against.
SEEDS = (
    42,
    123,
    456,
    789,
    1011,
)

# Fraction of each layer's weights a task's mask selects (paper's c).
# Every condition below runs once per density.
MASK_DENSITIES = (
    # 0.1,
    # 0.3,
    0.5,  # keep the trailing comma: without it this is a number, not a tuple
)

# Which MSCN parts are switched on (ablation). Every condition runs once per variant.
# synapses = parallel synapses per connection (paper's P); modulation = stage (c).
MSCN_VARIANTS = (
    {"synapses": 1, "modulation": False},  # stage (a): task masks only
    {"synapses": 3, "modulation": False},  # stage (a) + (b): parallel synapses
    {"synapses": 3, "modulation": True},   # stage (a) + (b) + (c): full MSCN
)

# Same training conditions as ewc/runEwcExperiments.py. Task mode only.
MSCN_EXPERIMENT_CONDITIONS = (
    {"epochs": 1, "time_steps": 2},
    {"epochs": 2, "time_steps": 4},
    {"epochs": 5, "time_steps": 7},
)

# --t-sweep: SNN only, epochs fixed at 5, so T's effect is separated from the
# epochs' (the grid above changes both together). T=7 is already condition 3.
# Modulation is left out: it made no difference in the grid.
T_SWEEP_CONDITIONS = (
    {"epochs": 5, "time_steps": 2},
    {"epochs": 5, "time_steps": 4},
)
T_SWEEP_VARIANTS = MSCN_VARIANTS[:2]


def run_grid(
    *,
    data_dir: str | Path = "data",
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    num_workers: int = 0,
    max_tasks: int | None = None,
    progress: bool = True,
    output_path: str | Path = "raw_results/mscn_experiments.json",
    resume: bool = False,
    t_sweep: bool = False,
) -> dict[str, Any]:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {"seeds": list(SEEDS), "conditions": []}
    models = ("snn",) if t_sweep else ("ann", "snn")
    conditions = T_SWEEP_CONDITIONS if t_sweep else MSCN_EXPERIMENT_CONDITIONS
    variants = T_SWEEP_VARIANTS if t_sweep else MSCN_VARIANTS

    def seeds_done(entry: dict[str, Any], model: str) -> set[int]:
        return {run["seed"] for run in entry[model]["runs"]}

    def complete(entry: dict[str, Any]) -> bool:
        return all(seeds_done(entry, m) >= set(SEEDS) for m in models)

    if resume and output.exists():
        results = json.loads(output.read_text(encoding="utf-8"))
        if results["seeds"] != list(SEEDS):
            raise ValueError(
                f"{output} was run with seeds {results['seeds']}, but SEEDS is now {list(SEEDS)}; "
                "use a new --output or restore the old seeds"
            )
        finished = sum(complete(c) for c in results["conditions"])
        print(f"Resuming from {output}: {finished} configuration(s) already done")

    def save() -> None:
        # Write to a temporary file, then swap it in: a disconnect mid-write
        # can't leave a half-written (unreadable) results file behind.
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps(results, indent=2), encoding="utf-8")
        temporary.replace(output)

    runs = [
        (c, d, v) for c in conditions for d in MASK_DENSITIES for v in variants
    ]
    for number, (condition, density, variant) in enumerate(runs, 1):
        settings = {
            "epochs": condition["epochs"], "snn_time_steps": condition["time_steps"],
            "scenario": "task", "mask_density": density, **variant,
        }
        entry = next(
            (c for c in results["conditions"] if all(c[k] == v for k, v in settings.items())), None
        )
        if entry is None:
            entry = {**settings, "ann": {"runs": []}, "snn": {"runs": []}}
            results["conditions"].append(entry)
        if complete(entry):
            print(f"Condition {number}/{len(runs)}: already in {output}, skipping")
            continue
        print(
            f"Condition {number}/{len(runs)}: {condition['epochs']} epochs, "
            f"{condition['time_steps']} SNN time steps, scenario=task, "
            f"mask_density={density}, synapses={variant['synapses']}, "
            f"modulation={variant['modulation']}"
        )
        common = dict(
            data_dir=data_dir, batch_size=batch_size, epochs=condition["epochs"],
            learning_rate=learning_rate, mask_density=density, **variant,
            num_workers=num_workers, max_tasks=max_tasks, progress=progress,
        )
        runners = {
            "ann": run_ann_mscn,
            "snn": lambda **kw: run_snn_mscn(time_steps=condition["time_steps"], **kw),
        }
        # One seed at a time, saving after each, so a stop loses at most one seed.
        # Each seed is seeded independently, so this matches running them together.
        for model in models:
            run = runners[model]
            for seed in SEEDS:
                if seed in seeds_done(entry, model):
                    print(f"{model.upper()} seed {seed}: already saved, skipping")
                    continue
                new_runs = run(**common, seeds=(seed,))
                entry[model] = summarize_model_results(entry[model]["runs"] + new_runs)
                save()
                print(f"Saved {model.upper()} seed {seed} to {output}")
        print(f"Saved completed condition to {output}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--output", default="raw_results/mscn_experiments.json")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument(
        "--resume", action="store_true",
        help="keep configurations already saved in --output and run only the rest",
    )
    parser.add_argument(
        "--t-sweep", action="store_true",
        help="SNN only: 5 epochs at T=2 and T=4, P=1 and P=3 (separates T from epochs)",
    )
    args = parser.parse_args()
    run_grid(
        data_dir=args.data_dir, batch_size=args.batch_size, learning_rate=args.learning_rate,
        num_workers=args.num_workers, max_tasks=args.max_tasks,
        progress=not args.no_progress, output_path=args.output, resume=args.resume,
        t_sweep=args.t_sweep,
    )
