"""Historical evaluation summary logic, adapted for offline output.
Source: train/analysis/upload_eval.py at preliminary commit 8144c27.
Changes: W&B logging and account metadata removed; exclusive local JSON output added.
Input: --set SUITE=JSON (organizer evaluator output); no evaluation is started.
"""
import argparse
import json

from pathlib import Path

METRIC_KEYS = [
    "mean_success_rate", "mean_collision_rate", "mean_avg_episode_time_sec",
    "mean_avg_cartesian_jerk", "mean_rms_cartesian_jerk",
    "mean_avg_joint_jerk", "mean_rms_joint_jerk", "mean_sparc",
    "mean_cartesian_path_length", "mean_joint_path_length", "mean_orientation_path_length",
]
TASK_METRIC_KEYS = [
    "collision_rate", "avg_episode_time_sec", "avg_cartesian_jerk", "rms_cartesian_jerk",
    "avg_joint_jerk", "rms_joint_jerk", "sparc",
    "cartesian_path_length", "joint_path_length", "orientation_path_length",
]

parser = argparse.ArgumentParser()
parser.add_argument("--output", required=True, help="New local JSON output path")
parser.add_argument("--set", action="append", required=True, metavar="SUITE=JSON")
parser.add_argument("--config", action="append", default=[], metavar="KEY=VALUE")
args = parser.parse_args()

config = dict(kv.split("=", 1) for kv in args.config)
columns = ["suite", "task", "success_rate"] + TASK_METRIC_KEYS
rows = []
summary = {}
for spec in args.set:
    suite, path = spec.split("=", 1)
    track = json.load(open(path))["tracks"][0]
    m = track["overall_metrics"]
    summary[f"success_rate/{suite}"] = m["mean_success_rate"]
    summary[f"overall_score_localweights/{suite}"] = track["overall_score"]
    for k in METRIC_KEYS:
        if k in m:
            summary[f"{k.removeprefix('mean_')}/{suite}"] = m[k]
    summary[f"n_episodes/{suite}"] = m.get("n_total_episodes")
    for t in track["tasks"]:
        tm = t["metrics"]
        rows.append([suite, t["task_name"], t["success_rate"],
                     *[tm.get(k) for k in TASK_METRIC_KEYS]])

output = Path(args.output)
with output.open("x") as f:
    json.dump({"config": config, "metrics": summary,
               "table": {"columns": columns, "data": rows}}, f, indent=2)
print(f"Saved local summary to {output}")
