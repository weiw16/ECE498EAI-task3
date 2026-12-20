"""Audit the frozen experiment and compare prior runs using the shared scorer."""
import csv
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

from nav.evaluate import recompute

root = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/v3-final")
methods = {"grounded_nav": "grounded_nav"}
for mode in ("h3","h1","h5","cache","dense","dense1","dense5","no_map"):
    methods["waypoint-"+mode] = mode


def read(path):
    return json.loads(path.read_text())


def save(name, rows):
    with (root / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


summary, episodes, paired = [], [], []
for split, count in [("development",8),("formal-30",24)]:
    task_path = Path("tasks",split+".json")
    ids = [t["id"] for t in read(task_path)["tasks"]]
    assert len(set(ids)) == count
    outcomes = {i:dict(split=split,task_id=i) for i in ids}
    ref = read(root / (split+"-h3") / "manifest.json")
    for name, config in methods.items():
        run = root / f"{split}-{config}"
        manifest = read(run / "manifest.json")
        assert manifest["task_ids"] == ids
        assert manifest["task_file_sha256"] == hashlib.sha256(task_path.read_bytes()).hexdigest()
        assert manifest["step_limit"] == manifest["call_limit"] == 30
        assert manifest["sources_sha256"] == ref["sources_sha256"]
        assert manifest["ai2thor"]["build"] == ref["ai2thor"]["build"]
        assert manifest["model"]["device"] == "cuda"
        assert manifest["ai2thor"]["render_depth"]
        assert manifest["model"]["weights_sha256"] == ref["model"]["weights_sha256"]
        strategy = Path(manifest["strategy"])
        # Original manifests predate the file rename. Verify the same source bytes.
        if strategy == Path("examples/subgoal_v3.py"):
            strategy = Path("examples/waypoint_nav.py")
        assert manifest["strategy_sha256"] == hashlib.sha256(strategy.read_bytes()).hexdigest()
        rows = []
        for task, record in zip(ids,csv.DictReader((run/"summary.csv").open()),strict=True):
            ep = run / task
            row = recompute(ep)
            assert {k:str(v) for k,v in row.items()} == record and task == row["task_id"]
            assert row["termination"] in ("step_budget","call_budget","stop")
            assert max(row["rounds"],row["model_calls"]) <= 30
            trace = [json.loads(line) for line in (ep/"rounds.jsonl").read_text().splitlines()]
            plans = ""
            if name.startswith("waypoint-"):
                for t in trace:
                    d = t["strategy_diagnostics"]
                    assert d["horizon"] == (int(config[-1]) if config[-1].isdigit() else 3)
                    assert d["mode"] == ("adaptive" if config.startswith("h") else config.rstrip("15"))
                    assert int(d["queried"]) == len(t["requests"])
                plans = d["plans"]
            outcomes[task][name] = row["success"]
            rows.append(dict(split=split,method=name,**row,plans=plans,seconds=read(ep/"result.json")["elapsed_seconds"]))
        episodes.extend(rows)
        totals = {k:sum(r[k] for r in rows) for k in ("success","rounds","model_calls","blocked_actions","illegal_outputs","invalid_actions","early_stop")}
        summary.append(dict(split=split,method=name,n=count,**totals,
                            budget=count-totals["success"]-totals["early_stop"],
                            avg_path_m=round(mean(r["path_m"] for r in rows),3),
                            avg_seconds=round(mean(r["seconds"] for r in rows),3),
                            plans=sum(r["plans"] or 0 for r in rows) or ""))
    paired.extend(outcomes.values())
save("summary.csv",summary)
save("episodes.csv",episodes)
save("paired.csv",paired)
print("Verified",len(episodes),"episodes")

