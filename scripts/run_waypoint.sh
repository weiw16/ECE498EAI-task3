#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-runs/waypoint-$(date +%Y%m%d-%H%M%S)}
mkdir "$out"
python -m unittest discover -s tests
sha256sum examples/{grounded_nav,waypoint_nav}.py nav/*.py tasks/*.json examples/collision-replay/manifest.json > "$out/frozen.sha256"
python -m pip freeze > "$out/packages.txt"
for split in development formal-30; do
  for config in grounded_nav h3 h1 h5 dense dense1 dense5 cache no_map; do
    strategy=examples/waypoint_nav.py
    export V3_MODE=adaptive V3_H=3
    case "$config" in
      grounded_nav) strategy=examples/grounded_nav.py ;;
      h*) export V3_H=${config#h} ;;
      dense1|dense5) export V3_MODE=dense V3_H=${config#dense} ;;
      *) export V3_MODE=$config ;;
    esac
    echo "$split $config"
    python -m nav run --tasks "tasks/$split.json" --model owlvit --device cuda \
      --steps 30 --calls 30 --teammate-reproduction examples/collision-replay/manifest.json \
      --strategy "$strategy" --out "$out/$split-$config"
  done
done
sha256sum -c --quiet "$out/frozen.sha256"
PYTHONPATH=. python scripts/audit_waypoint.py "$out"
