---
description: 开一组 A/B 对战（预注册 → 在 Ruiqi 电脑上跑 → 配对比较 → 写进 docs）
argument-hint: <要测的改动或参数，例如 "--pf-reads-aggr 0.6,0.7">
---

要测的改动：$ARGUMENTS

按顺序做，每一步做完再进下一步。规则以 `CLAUDE.md` 为准。

## 1. 预注册（开跑前）

- 确认对照组 A：通常是实盘参数（`scripts/live_server.py` 的默认值对应的 `gto_vs_bots.py`
  参数），能复用已经跑完的同设置结果就复用（例如 `experiments\pf-range\PF-*`），省一半时间。
- 实验组 B = A + 这次的改动，其他参数完全相同。
- 在对应的 `docs/phase*.md`（没有就新建）写一节「Check (decided before running)」：
  两组的完整命令、样本量、比较方法和采用标准
  （**合并 B − A 均值 > 0 且 95% CI 下限 ≥ −20 bb/100，无崩溃**），以及已知的偏差或风险。
- 改动如果需要新代码：从 `claude/project-thread-98ey6t` 拉分支，先写测试，`uv run pytest`
  全过后推上去开 draft PR（base = 98ey6t）。

## 2. 在 Ruiqi 电脑上跑（先问）

- **开跑前在线程里问 Ruiqi**，说清楚要跑什么、预计多久、会不会占 GPU（他可能在玩游戏）。
- 单挑对战默认：6 个 `_v2` 机器人（`--opponents nit_v2,tag_v2,lag_v2,station_v2,maniac_v2,passive_v2`，
  `compare_runs.py` 也要加同样的 `--opponents`；不用旧版）× `--decks 500` × 种子 `--seed 0` 和 `--seed 10`，
  加 `--hand-seeds --save-hands`，每个种子一个 `--tag`（例如 `XX-s0`、`XX-s10`），
  `--out-dir experiments\<实验名>`。6 人桌用 `scripts/ring_vs_bots.py`。
- 用 PC 上的 worktree（先 `git fetch` + checkout 到 PR 的新提交），`.venv` 用 worktree 自己的。
- 每个种子一个计划任务 `apai-<实验名>-s0` / `-s10`，跑 `apai-work\run_*.py` 包装脚本
  （pythonw、LOW_RAM 看门狗、`--resume`、job object、`run.log` 以 `# ALL_DONE` 结尾）。
  种子顺序跑比并行跑更稳（两个并行共享 GPU，各慢约 2 倍）。
- 设 `PYTHONUTF8=1`。永远不要按名字杀 gto-server。
- 跑的过程中用 `/check-pc` 查进度和 GPU；明显变慢时先看是不是掉回了 CPU。

## 3. 比较

```bash
python scripts/compare_runs.py \
  --a s0=<A目录>/<A-tag-s0> s10=<A目录>/<A-tag-s10> \
  --b s0=<实验目录>/<B-tag-s0> s10=<实验目录>/<B-tag-s10> \
  --from-deck 25 --out experiments/<实验名>/compare.json
```

对手是 `_v3` 机器人的单挑对战，再跑 `scripts/compare_less_luck.py`（用法见文件开头）：它去掉大部分
运气，误差约为一半。两个分数都要写，以它为准（`docs/phase12-low-variance-compare.md`）。
其他机器人只能用 `compare_runs.py`。

（6 人桌用 `scripts/compare_ring.py <A> <B>`。两组不能配对时脚本会停下并说明原因；
`--allow-partial` 只用来中途看一眼，不能拿来做决定。）记下：合并均值和 95% CI（含 bootstrap）、
每个种子、每个机器人、≥50bb 大注的手数和输赢、健康情况（重试次数、求解错误、fallback、
每手耗时）。

## 4. 写结果并决定

- 在同一个 docs 文件加「Result (<日期>)」：上面的数字、按机器人拆分、健康情况，
  以及按预注册标准得出的 **Decision**。输了也要写，并尽量写出可能的原因（标明是否已证实）。
- 通过：改 `scripts/live_server.py` 的默认值并保留关闭开关，写进 PR，
  **请 Ruiqi 批准合并 PR 和更新实盘**（pull `live-suggest` + 重启建议服务），不要自己上线。
- 没通过：实盘不动，PR 里只留文档或可选开关。
- 在线程里用中文向 Ruiqi 汇报：一句话结论、关键数字、下一步建议。
