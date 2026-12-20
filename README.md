# Task 3 · Short-Horizon Waypoint Navigation

Task 3 在小组公共框架上独立实现了短期航点导航。策略用 OWL-ViT 和深度图估计目标位置，结合障碍分布选择接下来几步的航点。遇阻或目标位置明显变化时重新规划，连续接近目标时复用可靠观测，减少重复检测。

## 实验结果

固定 24 道正式题，每题最多 30 步、30 次模型调用。进入目标 1 米范围并主动停止计为成功。H 表示一个子目标最多持续的动作数。

| 策略 | 成功 | 受阻次数 | 模型调用 |
|---|---:|---:|---:|
| Grounded Navigation | 13/24 | 37 | 322 |
| Waypoint Navigation（H=3，主配置） | 16/24 | 10 | 264 |
| Waypoint Navigation（H=5） | 17/24 | 6 | 240 |

主配置比基线多完成 3 题，受阻减少 73%，模型调用减少 18%。H=5 是本轮复测中表现较好的配置。

## 运行

本仓库依赖[小组公共框架 task1-handoff](https://github.com/runzhang51/task1-navigation/tree/7c34c96ea4a5d98f7a63d63ea9e342019d636f44/task1-handoff)。将本仓库的 `examples/`、`tests/`、`scripts/` 合入框架同名目录，保留原有文件。准备好 AI2-THOR、OWL-ViT 和 CUDA 版 PyTorch 后，在框架根目录运行。下方第一行是本机环境脚本，其他机器请改为激活自己的环境。

策略入口为 `examples/waypoint_nav.py`。在已配置的 WSL 环境中运行单题：

```bash
source ~/ece498-gpu.sh
V3_H=3 V3_MODE=adaptive python -m nav run \
  --tasks tasks/development.json --task eb-base-05 \
  --strategy examples/waypoint_nav.py --model owlvit --device cuda \
  --steps 30 --calls 30 --out "runs/waypoint-$(date +%Y%m%d-%H%M%S)"
```

运行全部基线及消融实验用 `bash scripts/run_waypoint.sh`。交付包中的 `results/summary.csv` 汇总了各组成绩。
