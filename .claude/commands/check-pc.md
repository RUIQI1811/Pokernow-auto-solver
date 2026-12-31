---
description: 检查 Ruiqi 电脑上的长任务：计划任务状态、GPU 是否掉回 CPU、run.log 是否 ALL_DONE
argument-hint: [任务名或实验名，可选，例如 apai-ring6-r6]
---

在 Ruiqi 的电脑上运行 `python scripts/pc/status.py $ARGUMENTS`（先设 `PYTHONUTF8=1`）。只看不动：不开、不停任务，不杀进程。
用几句中文告诉 Ruiqi：每个任务在跑、跑完还是停了，GPU 是否正常，按最近的速度还要多久，需要 Ruiqi 做什么。
