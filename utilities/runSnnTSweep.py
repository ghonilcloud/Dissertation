"""SNN time-step sweep for the baseline and EWC (task-incremental).

Same sweep as `runSynapticExperiments.py --t-sweep`: epochs fixed at 5, T = 2 and 4
(T = 7 is condition 3 of the main grid), so T's effect is separated from the epochs'.
Settings match raw_important_results/{baseline/task_cond123, ewc/task_ewc_cond123_secondrun}.json.
Saves after every seed; rerunning the same command skips seeds already saved.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import utilities.windowsTorchRuntime  # noqa: F401  (must come before torch)
from baseline.baselineSnn import run_experiment as run_baseline_snn
from baseline.runBaselineExperiments import summarize_model_results
from ewc.snnEwc import run_experiment as run_ewc_snn

SEEDS = (42, 123, 456, 789, 1011)
CONDITIONS = ({"epochs": 5, "time_steps": 2}, {"epochs": 5, "time_steps": 4})
METHODS = {
    "baseline": (run_baseline_snn, {}),
    "ewc": (run_ewc_snn, {"ewc_lambda": 100.0, "fisher_samples": 1024,
                          "fisher_method": "empirical", "replay_per_task": 0}),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="raw_results")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()

    for method, (run, extra) in METHODS.items():
        output = Path(args.output_dir) / f"{method}_snn_tsweep.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        results = (json.loads(output.read_text(encoding="utf-8")) if output.exists()
                   else {"seeds": list(SEEDS), "conditions": []})
        for condition in CONDITIONS:
            settings = {"epochs": condition["epochs"], "snn_time_steps": condition["time_steps"],
                        "scenario": "task", **extra}
            entry = next((c for c in results["conditions"]
                          if all(c.get(k) == v for k, v in settings.items())), None)
            if entry is None:
                entry = {**settings, "snn": {"runs": []}}
                results["conditions"].append(entry)
            for seed in SEEDS:
                if seed in {r["seed"] for r in entry["snn"]["runs"]}:
                    print(f"{method} T={condition['time_steps']} seed {seed}: already saved, skipping")
                    continue
                print(f"{method} SNN, 5 epochs, T={condition['time_steps']}, seed {seed}")
                new_runs = run(
                    data_dir=args.data_dir, epochs=condition["epochs"],
                    time_steps=condition["time_steps"], scenario="task", seeds=(seed,),
                    progress=not args.no_progress, **extra,
                )
                entry["snn"] = summarize_model_results(entry["snn"]["runs"] + new_runs)
                temporary = output.with_suffix(".tmp")  # atomic save
                temporary.write_text(json.dumps(results, indent=2), encoding="utf-8")
                temporary.replace(output)
                print(f"Saved {method} T={condition['time_steps']} seed {seed} to {output}")


if __name__ == "__main__":
    main()
