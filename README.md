# Adaptive Poker AI

自适应无限注德州扑克：本地模拟、对手建模、GTO 求解和针对对手的调整，再加一个 PokerNow 建议模式
（只提示，不点击；只用于自己开的、所有人知情的私人桌）。开发规则和自动检查见 [CLAUDE.md](CLAUDE.md)。

## 模块

| 模块 | 位置 | 内容 |
| --- | --- | --- |
| 核心数据结构 | `src/apai/core/` | `Observation` / `Action` / `ActionRecord` / `HandHistory` |
| 模拟环境 | `src/apai/env/` | 2–9 人 NLHE，基于 PokerKit；固定种子可复现发牌 |
| 智能体 | `src/apai/agents/` | 规则机器人；GTO、带读牌的偏移 GTO；多人桌 `ring_gto.py`；陪练 `sharingan.py` |
| 求解 | `src/apai/solvers/` | GTOpen 客户端、翻牌库、锁定对手策略、翻前范围读数 |
| 对手建模 | `src/apai/features/`、`src/apai/modeling/` | 按位置和街拆细的统计、贝叶斯画像、风格变化检测 |
| 评估 | `src/apai/eval/` | 座位轮转的双重发牌、BB/100、95% 置信区间；配对检查 |
| 数据 | `src/apai/data/`、`src/apai/storage/` | 导入 PokerNow 导出的日志；手牌写入 DuckDB |
| 实盘建议 | `src/apai/live/`、`userscripts/`、`scripts/live_server.py` | 浏览器脚本读牌桌，本地服务给建议；2–9 人 |

## 试过的打法

想试新打法先看这里：输过的不要原样重试。标准、数字和原因在各篇里。

| 结果 | 打法 |
| --- | --- |
| 实盘在用 | [偏移 GTO](docs/phase5-offset-gto.md)、[早点开始读牌](docs/phase6-early-read.md)、[信任度随手数上升](docs/phase6-trust-max.md)、[翻前范围读数和疯子限制](docs/phase6-preflop-range.md)、[6 人桌读牌](docs/phase7-six-max.md) |
| 深筹码下保留实盘设置 | [200bb](docs/phase6-deep-200bb.md)、[300 和 500bb](docs/phase6-deep-300-500bb.md) |
| 没通过，未采用 | [置信区间锁定](docs/phase6-ci-locks.md)、[按尺度分开读牌](docs/phase6-size-reads.md)、[PokerNow 按钮尺度树](docs/phase6-pokernow-tree.md)、[三档下注树](docs/phase6-multi-size-tree.md)、[相对读数](docs/phase6-relative-reads.md) |

背景和工具：[技术选型](docs/phase1-tech-selection.md)、[GTO 基线](docs/phase3-gto-baseline.md)、
[对手建模](docs/phase4-opponent-model.md)、[河牌核对](docs/river-cross-check-poker-solver.md)、
[Sharingan 陪练](docs/sparring-sharingan.md)。

## 快速开始

```bash
uv venv && uv pip install -e ".[dev]"
uv run pytest
# 6 人桌，盲注 1/2，100bb，6 类规则机器人对打 300 副牌（座位轮转后共 1800 手）
uv run apai sim --players 6 --decks 300 --agents tag,lag,nit,station,maniac,passive
```

## 验证

- `tests/test_differential_openspiel.py` 用 OpenSpiel `universal_poker`（ACPC 规则）核对规则引擎：2/3/6/9 人桌、
  随机 200–1000 筹码，每种桌型 300 手收益一致（平分底池时 ACPC 按分数分配、PokerKit 按整筹码分配，差值小于
  1 个筹码/底池）。
- `scripts/soak.py`：随机对局长测，筹码守恒 0 错误（2026-11-25：6 人桌 10 万手、9 人桌 3 万手、单挑 3 万手）。

## 约定

- 座位 0..n-1 固定，按钮每手顺时针移动一位。
- 下注金额一律表示“加注到”（raise to）本街总额。
- `HandHistory.hole_cards` 是模拟器的真值，只用于分析；任何对手建模代码只能使用
  `HandHistory.public_view()`，其中只保留摊牌亮出的牌。
