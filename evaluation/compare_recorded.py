"""Offline aggregation of archived task tables. No policy, simulator or network.

Added during portfolio preparation; this is not the original competition runner.
"""
import csv
import json
from pathlib import Path
from statistics import mean


def main():
    root = Path(__file__).resolve().parents[1]
    rows = []
    for label in ("smolvla_prior03", "pi05_base_n10", "pi05_lora_n10", "pi05_lora_n10_sg11"):
        evidence = json.loads((root / "evidence" / f"{label}.json").read_text())
        table = json.loads((root / "evidence" / f"{label}.tasks.json").read_text())
        tasks = [dict(zip(table["columns"], row)) for row in table["data"]]
        metrics = evidence["metrics"]
        for suite in sorted({r["suite"] for r in tasks}):
            subset = [r for r in tasks if r["suite"] == suite]
            success = mean(r["success_rate"] for r in subset)
            jerk = mean(r["rms_cartesian_jerk"] for r in subset)
            assert abs(success - metrics[f"success_rate/{suite}"]) < 1e-10
            assert abs(jerk - metrics[f"rms_cartesian_jerk/{suite}"]) < 1e-10
            rows.append(dict(model=label, run_id=evidence["run_id"], suite=suite,
                             tasks=len(subset), episodes=metrics[f"n_episodes/{suite}"],
                             success_rate=success, rms_cartesian_jerk=jerk))
    out = root / "results"
    out.mkdir(exist_ok=True)
    with (out / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Validated {len(rows)} suite summaries against archived task tables")
    return rows


if __name__ == "__main__":
    main()
