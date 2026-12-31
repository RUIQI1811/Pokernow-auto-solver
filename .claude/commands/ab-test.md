---
description: 开一组 A/B 对战（预注册 → 在 Ruiqi 电脑上跑 → 配对比较 → 写进 docs）
argument-hint: <要测的改动或参数，例如 "--pf-reads-aggr 0.6,0.7">
---

要测的改动：$ARGUMENTS

1. **计划**：在 `src/apai/eval/plans.py` 的 `PLANS` 加一项（问题、种子、改动、采用标准）。没有计划，长对战不会开跑。
   线索来自已有数据，或预计只有几个 bb/100 时，用 `Rule.BETTER`。再在对应的 `docs/phase*.md` 写明已知的偏差和风险。
   需要新代码就先写测试，开 draft PR。
2. **在 Ruiqi 电脑上跑**：照 `scripts/pc/run_match.py` 开头的步骤做，先跑试跑的种子。开跑前问 Ruiqi，说清楚跑什么、
   会不会占显卡。只改三人底池时用 `scripts/multiway_ab.py`，它只比较有多人决策的手，误差小得多。
3. **比较**：`scripts/compare_less_luck.py --plan <名字>`（多人桌 `scripts/compare_ring.py --plan <名字>`），输出里有
   `decision`。`scripts/compare_runs.py` 的分数一起报。
4. **写结果**：在同一个 docs 文件补「Result (<日期>)」：数字、按机器人拆分、健康情况、决定；输了也写，并写可能的原因
   （标明是否已证实）。更新两份 README 的「试过的打法」。通过了也不要自己上线：改默认值、保留关闭开关，再问 Ruiqi。
