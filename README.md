# Adaptive Poker AI

自适应无限注德州扑克研究系统：本地模拟、对手建模、GTO 与剥削策略、回测评估。

技术选型见 [docs/phase1-tech-selection.md](docs/phase1-tech-selection.md)；GTO 基线见 [docs/phase3-gto-baseline.md](docs/phase3-gto-baseline.md)；对手建模见 [docs/phase4-opponent-model.md](docs/phase4-opponent-model.md)。

> 所有自动化只在本地模拟或明确授权的测试桌上运行。系统不提供对真人牌局的实时辅助，
> 决策模块拿不到任何其他玩家的未公开底牌。

## 当前进度：Phase 4（对手建模）

| 模块 | 位置 | 状态 |
| --- | --- | --- |
| 核心数据结构 | `src/apai/core/types.py` | `Observation` / `Action` / `ActionRecord` / `HandHistory` |
| Game Environment | `src/apai/env/table.py` | 2–9 人 NLHE，基于 PokerKit；固定种子可复现发牌；`reset` 或 `persistent` 筹码模式 |
| 基准对手 | `src/apai/agents/` | 随机机器人；6 类规则机器人（Nit、TAG、LAG、Calling Station、Maniac、Tight Passive） |
| Backtesting / 评估 | `src/apai/eval/` | 座位轮转的双重发牌（duplicate）对局；BB/100、95% 置信区间、标准差、最大回撤 |
| Historical Database | `src/apai/storage/duckdb_store.py` | 手牌、座位、动作三张表写入 DuckDB |
| GTO Solver | `src/apai/solvers/` | GTOpen 本地服务的客户端；翻前解、单街求解、动作翻译、范围收窄 |
| 基线 GTO 智能体 | `src/apai/agents/gto_hu.py` | 单挑：翻前查表，翻牌查 GPU 预算的翻牌库，转牌、河牌按真实底池重新求解 |
| Feature Engineering | `src/apai/features/` | 按位置和街拆细的统计事件；决策情境 |
| Opponent Modeling | `src/apai/modeling/` | 贝叶斯混合先验画像、风格变化检测、情境下的行动概率 |
| Data Collector | `src/apai/data/` | 导入 PokerNow 官方导出的 CSV 日志（仅限自己开的、所有人知情的私人桌） |

## 快速开始

```bash
uv venv && uv pip install -e ".[dev]"
pytest
# 6 人桌，盲注 1/2，100bb，6 类规则机器人对打 300 副牌（座位轮转后共 1800 手）
apai sim --players 6 --decks 300 --agents tag,lag,nit,station,maniac,passive
```

## 验证

- `pytest`：51 个测试（其中 5 个需要 GTOpen，见 Phase 3 文档），包括对手建模的事件定义、翻前角色划分、先验恢复与强度上限、变化检测和 PokerNow 导入，包括翻牌库的花色不变性及其与实时求解的一致性、边池、单挑位置、可复现发牌、观测中无他人底牌、规则机器人风格差异，
  以及与 OpenSpiel `universal_poker`（ACPC 规则）的差分测试：2/3/6/9 人桌、随机 200–1000 筹码，
  每种桌型 300 手收益一致（平分底池时 ACPC 按分数分配、PokerKit 按整筹码分配，差值小于 1 个筹码/底池）。
- `scripts/soak.py`：随机对局长测，筹码守恒 0 错误。2026-11-25 结果：6 人桌 10 万手（224 手/秒）、
  9 人桌 3 万手（138 手/秒）、单挑 3 万手（809 手/秒），盲注 1/2、持续筹码 200–1000。

## 约定

- 座位 0..n-1 固定，按钮每手顺时针移动一位。
- 下注金额一律表示“加注到”（raise to）本街总额。
- `HandHistory.hole_cards` 是模拟器的真值，只用于分析；任何对手建模代码只能使用
  `HandHistory.public_view()`，其中只保留摊牌亮出的牌。
