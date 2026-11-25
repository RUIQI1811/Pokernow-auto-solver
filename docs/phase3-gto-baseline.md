# Phase 3：基线 GTO（单挑）

目标：用 GTOpen 做一个能在模拟器里实际打牌的 GTO 基线，作为后续剥削/自适应策略对照实验的参照组。
本阶段只做单挑；6-max / 9-max 的多人翻后求解放到后续阶段（GTOpen 的三人翻后仍是 beta）。

## 结构

| 部分 | 位置 | 说明 |
| --- | --- | --- |
| GTOpen 客户端 | `src/apai/solvers/gtopen.py` | 只走 HTTP JSON 接口（标准库 `urllib`），`GTOpenServer` 在空闲端口启动本地 `gto-server` |
| 翻前解 | `src/apai/solvers/preflop.py` | 求解后把整棵翻前树（单挑约 50 个节点）复制到 Python，含每个摊池节点导出的翻后范围 |
| 翻后单街求解 | `src/apai/solvers/postflop.py` | 建 spot、求解、节点缓存、动作翻译、按到达概率收窄范围 |
| 手牌分类 | `src/apai/solvers/ranges.py` | 与 GTOpen 一致的 169 类索引 |
| GTO 智能体 | `src/apai/agents/gto_hu.py` | `HeadsUpGtoAgent` |
| GTOpen 构建 | `scripts/build_gtopen.sh` | 固定在 commit `cb52f9a68`（1.7.1），有 NVIDIA 运行时就带 GPU 编译 |

## 智能体怎么决策

1. **翻前**：按有效筹码（以 10bb 为一档）求解单挑翻前博弈，按手牌类别查策略后随机抽样。
   对手的加注额不在树上时，按对数距离映射到最近的尺寸；全下映射到 jam。
2. **每条街重新求解**：翻牌用翻前解导出的范围；转牌、河牌用上一条街的解，沿实际行动线
   和新发的公共牌，取双方每个组合的到达概率作为新范围。底池和后手一律用真实筹码，
   所以离树下注造成的误差只留在当前这一条街里。
3. **离树兜底**：实际行动线在树上走不通时（例如对手在没有再加注选项的地方再加注），
   本手剩余部分改用简单的底池赔率规则，并计入 `stats["fallback"]`。实验日志里都会报告兜底比例。

合规：决策只用自己的底牌、公共牌和公开行动。范围来自求解器的策略，不来自对手的底牌。

## 求解成本（本次云端 4 核 CPU，无 GPU）

| 局面 | 树规模 | 用时 |
| --- | --- | --- |
| 单挑翻前，100bb | 46 节点 | 约 0.1 秒收敛（gap < 0.01bb） |
| 河牌，宽范围 | 33 节点 | 约 0.1 秒，可剥削度 0.28% |
| 转牌，宽范围，含加注和全下 | 4,209 节点 / 14MB | 约 4 秒，可剥削度 0.39% |
| 翻牌，单挑翻前全范围，每街一个下注 + 一个加注 + 全下 | 126 万节点 / 4.2GB | 2 分钟只跑 18 轮，不可用 |
| 翻牌，只有一个下注、没有加注 | 15 万节点 / 0.5GB | 60 轮 51 秒 |
| 翻牌，翻牌一个下注一个加注、转河各一个下注（`FLOP_TREE`，默认） | 25 万节点 / 0.8GB | 按节点数估计约 80 秒 60 轮 |

结论：在 CPU 上逐手求解翻牌是瓶颈，转牌和河牌可以实时重解。翻牌有两条路：
在 GPU 上直接求解（GTOpen 支持 CUDA），或者离线预先算好一批代表性翻牌做成“翻牌库”。
这一步等长时间运行的位置定下来后再做。

## 与 TexasSolver 交叉验证

`scripts/cross_check_texassolver.py`：同一组范围、尺寸和全下阈值，分别交给 GTOpen 和 TexasSolver
（AGPL，只作为外部程序调用，不进入本仓库）求解，比较 OOP 根节点和 IP 面对过牌时的范围加权动作频率，
以及逐组合策略的平均总变差距离。两个求解器可能收敛到不同的均衡，所以这里只报告差异，不做断言。

2026-11-25 结果（`experiments/20261125-cross-check/results.json`，目标可剥削度 0.3%）：

| 局面 | GTOpen 用时 | TexasSolver 用时 | 过牌频率 GTOpen / TS | 最大聚合频率差 | 平均逐组合距离 |
| --- | --- | --- | --- | --- | --- |
| 河牌 QsJh2h8d3c，底池 50 / 后手 200 | 0.1 秒 | 5.5 秒 | 87.0% / 88.2% | 6.4% | 0.07 |
| 河牌 Ks7d2c2hTs，60 / 150 | 0.1 秒 | 4.6 秒 | 93.3% / 95.7% | 2.4% | 0.05 |
| 河牌 9h8h4cAh5s，40 / 160 | 0.1 秒 | 4.7 秒 | 84.4% / 85.6% | 6.4% | 0.09 |
| 转牌 QsJh2h8d，50 / 200 | 2.3 秒 | 6.6 秒 | 96.9% / 94.5% | 3.3% | 0.10 |

过牌频率相差 1–3 个百分点；较大的差异主要出现在同方向的两个下注尺寸之间如何分配
（例如 25 和 50 的比例），这在多尺寸树里本来就不唯一。TexasSolver 的用时包含进程启动和建树。

## 模拟对局

`scripts/gto_vs_bots.py`：GTO 智能体分别对 6 类规则机器人做单挑双重发牌对局，结果和求解统计
写到 `experiments/<日期>-gto-vs-bots/<tag>.json`。

## 在 GitHub 上跑长时间实验

长时间运行统一放在 GitHub Actions（`.github/workflows/long-run.yml`）：

1. 在 `.github/run/gto-vs-bots.json` 里改对手、分片数、每片副牌数和每条街的迭代次数。
2. 推送一个名为 `runs/<名字>` 的分支，工作流自动开始。每个“对手 × 分片”是一个任务（GitHub 每个任务最长 6 小时），
   求解器只编译一次并缓存。
3. 最后一个任务合并所有分片（`scripts/merge_runs.py`），把汇总表写到运行页面，
   并把全部结果提交到同一分支的 `experiments/<日期>-<名字>/`。

GitHub 的机器是 4 核 CPU、没有 GPU。私有仓库每月有免费分钟额度，大规模运行前先估算用量。

## 运行

```bash
scripts/build_gtopen.sh ../GTOpen && export GTOPEN_DIR=../GTOpen
pytest                                  # 没有 GTOpen 时，3 个集成测试自动跳过
python scripts/gto_vs_bots.py --decks 200 --tag baseline
```

GPU 版 GTOpen 需要能找到 CUDA 的 nvrtc 库（见 GTOpen 的 `start.sh`），`GTOpenServer` 会把当前环境变量原样传给它。
