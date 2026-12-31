# Adaptive Poker AI

中文 | [English](README.en.md)

自适应无限注德州扑克 AI。它用 GTOpen 实时求解，记录每个对手怎么打，再按读到的习惯调整打法。
在 PokerNow 上它只显示建议，每个动作都由你自己点。只用于自己开的、所有人知情的私人桌。

开发规则和自动检查见 [CLAUDE.md](CLAUDE.md)。

## 实盘现在怎么打

| 桌上人数 | 打法 |
| --- | --- |
| 2 人 | 每条街实时求解，按[从真人手牌训练的读牌](docs/phase13-trained-read.md)针对对手：新对手前 25 手按纯 GTO 打，之后随着看过他的牌越多、针对得越多，200 手到顶。筹码超过 400bb 或不到 40bb 时用按次数统计的旧读数：第 50 手开始用，打得越多信得越多（上限 60%），河牌读数想全下、而手牌打不过 90% 的牌时改按 GTO 打 |
| 3–9 人 | 翻前查事先解好的表。两人看翻牌时同样实时求解，用按次数统计的读数，但没有上面的河牌保护。三人看翻牌用[多人底池求解](docs/phase9-multiway-search.md)，四人以上用简单规则 |

默认参数都在 `scripts/live_server.py`，大多数打法能用参数单独关掉。

强度只在模拟里测过，对手是机器人，没有对真人测过：

- 单挑 100bb，对照着真人手牌做的 `_v3` 机器人：加河牌保护之前，实盘版和纯 GTO 分不出差别
  （[−1.4 ±12.5 bb/100](docs/phase12-low-variance-compare.md)）。河牌保护比不加多赢 +11.9 ±2.8 bb/100，
  从真人手牌训练的读牌又多赢 [+16.9 ±12.6 bb/100](docs/phase13-trained-read.md)。
- 6 人桌的三人底池，同样对 `_v3`：多人求解比简单规则每手多赢 [+2.54 ±0.98 bb](docs/phase9-multiway-search.md)
  （已有对手 500 手记录时；新对手 +1.29 ±0.88，用 100 手记录）。
- 更早的大幅领先（例如单挑 +203 bb/100）来自几乎不弃牌的旧版机器人，不要当成真实水平。

## 使用实盘建议

需要 Python 3.11 以上、[uv](https://docs.astral.sh/uv/)、Rust 工具链，最好有 NVIDIA 显卡（没有也能跑，求解会慢很多）。
Windows 上编译和 CUDA 的注意事项见 [GTO 基线](docs/phase3-gto-baseline.md)末尾。

1. 安装本项目，并编译固定版本的 GTOpen：

   ```bash
   uv venv && uv pip install -e ".[dev]"
   scripts/build_gtopen.sh ../GTOpen
   export GTOPEN_DIR=$PWD/../GTOpen
   ```

   Windows 上改设 `GTOPEN_BIN`，指向 `gto-server.exe`。

2. 要打 3 人以上的桌，为每种人数解一次翻前表。没有对应人数的表时，那种桌子不给建议：

   ```bash
   uv run python scripts/solve_ring_preflop.py --players 6 --name ring6-100bb
   ```

   在 16 GB 显存的显卡上，7 人加 `--max-raises 3`，8 人和 9 人加 `--max-raises 2`。更大的树要么放不下，要么要解十几个小时。

3. 可选：预先算好单挑翻牌库。不建也能用，翻牌改为实时求解：

   ```bash
   uv run python scripts/build_flop_library.py --out ../flop_library --stacks 100 --lines 2-1,1-0,2-2-1
   ```

4. 在自己的 Chrome 里装 Tampermonkey，添加 `userscripts/apai-suggest.user.js`。
5. 启动本地服务，保持窗口开着（没建翻牌库就去掉 `--flop-library`）：

   ```bash
   uv run python scripts/live_server.py --flop-library ../flop_library
   ```

6. 打开 PokerNow 私人桌坐下。轮到你时，牌桌左上角会显示建议。

对手的读数按名字存在 `live_reads.json`，下次接着用。

## 模块

| 模块 | 位置 | 内容 |
| --- | --- | --- |
| 核心数据结构 | `src/apai/core/` | `Observation` / `Action` / `ActionRecord` / `HandHistory` |
| 模拟环境 | `src/apai/env/` | 2–9 人 NLHE，基于 PokerKit；固定种子可复现发牌 |
| 智能体 | `src/apai/agents/` | 单挑：纯 GTO `gto_hu.py`、训练出来的读牌 `trained_gto.py`（实盘）、按次数统计的读数 `offset_gto.py`（实盘，深筹码）；多人桌 `ring_gto.py` |
| 对手机器人 | `src/apai/agents/` | 规则机器人 `rule_based.py`、照真人手牌做的 `_v3` `human_like.py`、打法古怪或中途变招的 `odd.py`、仿写的 Pluribus `sharingan.py` |
| 求解 | `src/apai/solvers/` | GTOpen 客户端、翻牌库、锁定对手策略、翻前范围读数、多人底池 `multiway.py` |
| 对手建模 | `src/apai/features/`、`src/apai/modeling/` | 按位置和街拆细的统计、贝叶斯画像、风格变化检测、从真人手牌训练的读牌 |
| 评估 | `src/apai/eval/` | 座位轮转的双重发牌、BB/100、95% 置信区间；配对检查；去掉大部分运气的打分 `luck.py` |
| 数据 | `src/apai/data/`、`src/apai/storage/` | 导入 PokerNow 导出的日志和 PHH 手牌；手牌写入 DuckDB |
| 实盘建议 | `src/apai/live/`、`userscripts/`、`scripts/live_server.py` | 浏览器脚本读牌桌，本地服务给建议；2–9 人 |

## 试过的打法

想试新打法先看这里：输过的不要原样重试。标准、数字和原因在各篇里。

| 结果 | 打法 |
| --- | --- |
| 实盘在用 | [偏移 GTO](docs/phase5-offset-gto.md)、[早点开始读牌](docs/phase6-early-read.md)、[信任度随手数上升](docs/phase6-trust-max.md)、[翻前范围读数和疯子限制](docs/phase6-preflop-range.md)、[多人桌和读牌](docs/phase7-six-max.md)、[三人底池求解](docs/phase9-multiway-search.md)、[河牌全下保护](docs/phase12-low-variance-compare.md)、[从真人手牌训练的读牌](docs/phase13-trained-read.md) |
| 深筹码下保留实盘设置 | [200bb](docs/phase6-deep-200bb.md)、[300 和 500bb](docs/phase6-deep-300-500bb.md) |
| 做好了，还没对战 | [从 GTO 起步、信任要靠他自己的牌挣的读牌](docs/phase14-gto-start.md)（`--read-start gto`，默认关闭） |
| 没通过，未采用 | [置信区间锁定](docs/phase6-ci-locks.md)、[按尺度分开读牌](docs/phase6-size-reads.md)、[PokerNow 按钮尺度树](docs/phase6-pokernow-tree.md)、[三档下注树](docs/phase6-multi-size-tree.md)、[相对读数](docs/phase6-relative-reads.md)、[按真实尺度重算、弃牌曲线、加注单独读](docs/phase8-dynamic-size.md)、[河牌完全不用读数](docs/phase12-low-variance-compare.md) |

背景和工具：[技术选型](docs/phase1-tech-selection.md)、[GTO 基线](docs/phase3-gto-baseline.md)、
[对手建模](docs/phase4-opponent-model.md)、[`_v3` 真人风格机器人](docs/phase11-human-bots.md)、
[误差减半的对战打分](docs/phase12-low-variance-compare.md)、[河牌核对](docs/river-cross-check-poker-solver.md)、
[Sharingan 陪练](docs/sparring-sharingan.md)。

## 模拟和对战

```bash
uv run pytest
# 6 人桌，盲注 1/2，100bb，6 个 _v3 机器人对打 300 副牌（座位轮转后共 1800 手）
uv run apai sim --players 6 --decks 300 --agents tag_v3,lag_v3,nit_v3,station_v3,maniac_v3,passive_v3
# 纯 GTO 单挑一个机器人（需要 GTOpen）
uv run python scripts/gto_vs_bots.py --opponents tag_v3 --decks 20 --tag try
```

机器人有三代。`tag` 这类不带后缀的几乎不弃牌，已经不用来做判断。`_v2` 会对下注弃牌。`_v3` 照 2009 年公开的
真人手牌拟合，现在的对战以它为准。多人桌对战用 `scripts/ring_vs_bots.py`，正式的 A/B 对战流程见
[`/ab-test`](.claude/commands/ab-test.md)。

## 验证

- `tests/test_differential_openspiel.py` 用 OpenSpiel `universal_poker`（ACPC 规则）核对规则引擎：2/3/6/9 人桌、
  随机 200–1000 筹码，每种桌型 300 手收益一致（平分底池时 ACPC 按分数分配、PokerKit 按整筹码分配，差值小于
  1 个筹码/底池）。
- `scripts/cross_check_poker_solver.py` 用另一个求解器核对 GTOpen 的河牌解：42 个局面全部对得上。
- `scripts/soak.py`：随机对局长测，筹码守恒 0 错误（2026-11-25：6 人桌 10 万手、9 人桌 3 万手、单挑 3 万手）。

## 约定

- 座位 0..n-1 固定，按钮每手顺时针移动一位。
- 下注金额一律表示“加注到”（raise to）本街总额。
- `HandHistory.hole_cards` 是模拟器的真值，只用于分析；任何对手建模代码只能使用
  `HandHistory.public_view()`，其中只保留摊牌亮出的牌。
