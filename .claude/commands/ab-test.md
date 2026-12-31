---
description: 开一组 A/B 对战（预注册 → 在 Ruiqi 电脑上跑 → 配对比较 → 写进 docs）
argument-hint: <要测的改动或参数，例如 "--pf-reads-aggr 0.6,0.7">
---

要测的改动：$ARGUMENTS

按顺序做，每一步做完再进下一步。规则以 `CLAUDE.md` 为准。

## 1. 预注册（开跑前）

- 确认对照组 A：通常是实盘参数。`gto_vs_bots.py` 的默认值不是实盘设置，要写全；现成的一组在
  `docs/phase13-trained-read.md` 的「Match」B 组加 `--trust-ramp 200`（40 到 400bb；更深或更浅是 A 组），用前和 `scripts/live_server.py` 的默认值核对一遍
  （实盘多一个 `--pure-above 0.8`，对战里一直不加）。同设置、同种子、同机器人的结果已经跑完就复用，省一半时间。
- 实验组 B = A + 这次的改动，其他参数完全相同。
- 在对应的 `docs/phase*.md`（没有就新建）写一节「Check (decided before running)」：
  两组的完整命令、样本量、比较方法和采用标准
  （**合并 B − A 均值 > 0 且 95% CI 下限 ≥ −20 bb/100，无崩溃**），以及已知的偏差或风险。
  线索是从已有数据里挑出来的，或者预计只有几个 bb/100 时，改成要求整个区间 > 0，并用没用过的种子。
- 改动如果需要新代码：从 `claude/project-thread-98ey6t` 拉分支，先写测试，`uv run pytest`
  全过后推上去开 draft PR（base = 98ey6t）。

## 2. 在 Ruiqi 电脑上跑（先问）

- **开跑前在线程里问 Ruiqi**，说清楚要跑什么、预计多久、会不会占 GPU（他可能在玩游戏）。
- 单挑对战默认：6 个 `_v3` 机器人（`--opponents nit_v3,tag_v3,lag_v3,station_v3,maniac_v3,passive_v3`，
  `compare_runs.py` 也要加同样的 `--opponents`）× `--decks 500` × 两个种子（用过哪些见 `CLAUDE.md`），
  加 `--hand-seeds --save-hands`，每个种子一个 `--tag`（例如 `XX-s70`、`XX-s80`），
  `--out-dir experiments\<实验名>`。
- 多人桌用 `scripts/ring_vs_bots.py`，`--lineups` 写明 `_v3` 阵容（现成的三桌在
  `scripts/pc/run_multiway_v3.py` 的 `TABLES`），实盘对照要加 `--multiway-search`。只改三人底池时用
  `scripts/multiway_ab.py`，它只比较有多人决策的手，误差小得多。
- 给实验建自己的 worktree（先 `git fetch`，再 checkout 到 PR 的新提交）。不要用 `live-suggest`，
  也不要动别的任务正在用的 worktree。
- 每个种子一个计划任务 `apai-<实验名>-s70` / `-s80`，跑 `apai-work\run_*.py` 包装脚本
  （pythonw、LOW_RAM 看门狗、`--resume`、job object、`run.log` 以 `# ALL_DONE` 结尾）。
  新脚本照 `scripts/pc/run_jam_guard.py` 写，并提交到 `scripts/pc/`。先跑一小段冒烟测试。
  种子顺序跑比并行跑更稳（两个并行共享 GPU，各慢约 2 倍）。
- 设 `PYTHONUTF8=1`。永远不要按名字杀 gto-server。
- 跑的过程中用 `/check-pc` 查进度和 GPU；明显变慢时先看是不是掉回了 CPU。

## 3. 比较

```bash
python scripts/compare_runs.py \
  --a s70=<A目录>/<A-tag-s70> s80=<A目录>/<A-tag-s80> \
  --b s70=<实验目录>/<B-tag-s70> s80=<实验目录>/<B-tag-s80> \
  --opponents nit_v3,tag_v3,lag_v3,station_v3,maniac_v3,passive_v3 \
  --from-deck 25 --out experiments/<实验名>/compare.json
```

对手是 `_v3`、`odd` 或 `shift` 机器人的单挑对战，再跑 `scripts/compare_less_luck.py`（用法见文件开头）：它去掉大部分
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
- 没通过：实盘不动，PR 里只留文档或可选开关，CI 全绿后自己合并。
- 两种情况都要更新 `README.md` 和 `README.en.md` 的「试过的打法」表；实盘变了，再改两边
  开头的「实盘现在怎么打」。
- 在线程里用中文向 Ruiqi 汇报：一句话结论、关键数字、下一步建议。
