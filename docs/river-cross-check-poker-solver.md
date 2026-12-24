# 用 poker_solver 核对 GTOpen 的河牌解

Ruiqi 2026-12-23 要求试着接入 Noam Brown 的 [poker_solver](https://github.com/noambrown/poker_solver)
（MIT，C++，只算河牌、只算单挑、单线程 CPU、不能锁定对手策略）。
它不能替代 GTOpen，这里拿它当独立参照：两边在**完全相同**的下注树和范围上求解，看 GTOpen 的河牌解对不对。

只是研究工具。智能体和实盘建议服务都不引用它，没有新开关，实盘不变。

## 结构

| 部分 | 位置 |
| --- | --- |
| 下载固定版本、打补丁、编译 | `scripts/build_poker_solver.sh` |
| 补丁：让它接受一棵现成的下注树 | `scripts/patches/poker_solver-explicit-tree.patch` |
| 独立的可剥削度计算 + poker_solver 调用 + 比较 | `src/apai/solvers/river_check.py` |
| 批量核对脚本 | `scripts/cross_check_poker_solver.py` |
| 测试 | `tests/test_river_check.py`（没有两个求解器时，相关测试跳过） |

- **为什么要补丁**：原版所有下注和加注共用一组尺寸，也没有 GTOpen 的“接近全下就直接全下”，
  建不出我们实际用的树（下注 75%、加注 100%、全下）。README 里写的分开设尺寸的字段，C++ 版并不读取。
  补丁只加读取现成树的入口，不碰求解算法。用没打补丁的程序会直接报错，不会悄悄算错树。
- **第三方裁判**：`Evaluator` 用 numpy 逐手牌对逐手牌算最佳应对，牌力用 phevaluator，
  不依赖任何一个求解器。测试里用教科书式的“坚果或空气”局面和逐副牌枚举验证过。
- **判定**：每个求解器自报的可剥削度要和裁判量出来的一致（误差 ≤ 底池 0.05%），两边推出的
  局面价值区间要有重叠。动作频率只报告不判定，因为一个局面可以有多个均衡。

## 结果（2026-12-23，云端 4 核 CPU）

局面这样生成：单挑翻前解的范围（limp / 加注 / 3-bet 底池，100/200/500bb）→ 随机翻牌和转牌 →
解转牌 → 按双方策略走到河牌。翻牌街的行动跳过了，所以范围比实战略宽。
GTOpen 用实盘同样的河牌设置（最多 300 轮，目标 0.5%）；poker_solver 用 DCFR（与 GTOpen 同类算法）解到 0.5%，
再用 CFR+（不同算法）解到 0.05% 当参照。

| | 默认树 | pokernow / multi_allin 树 |
| --- | ---: | ---: |
| 局面数 | 30 | 12 |
| 对不上的局面 | **0** | **0** |
| GTOpen 自报与裁判实测的可剥削度最大差 | < 0.00001% | < 0.00001% |
| 局面价值最大差（对 CFR+ 参照，占底池） | 0.36% | 0.16% |
| 根节点动作频率最大差：中位数 / 最大（对 CFR+） | 2.5 / 21 个百分点 | 5.9 / 17 个百分点 |
| 求解用时中位数：GTOpen（4 线程） / poker_solver（1 线程） | 72 / 194 毫秒 | 143 / 355 毫秒 |
| 每轮用时中位数 | 0.55 / 1.05 毫秒 | 1.06 / 2.03 毫秒 |

原始结果：`experiments/20261223-poker-solver-check/`。

读法：

1. **GTOpen 的河牌解是对的**，它自报的可剥削度可信。频率差得最大的局面（21 个百分点），
   价值只差底池的 0.22%，属于多个打法几乎一样好，不是错误。
2. **速度上没有理由换**：GTOpen 每轮快约一倍。把 GTOpen 也限成 1 个线程重测 8 个局面，结论不变
   （每轮 0.47 对 0.88 毫秒）。poker_solver 只在 10、20、40……轮检查是否达标，常会多算，
   所以总用时对它略不利，看每轮用时更公平。Ruiqi 电脑上 GTOpen 走显卡，这里没测。
3. **附带发现**：默认树 30 个局面里有 5 个、其他树 12 个里有 1 个，GTOpen 跑满 300 轮仍没到 0.5% 的目标，
   默认树这 5 个都是 200/500bb 的 limp 小底池，最差 2.7%。那是 4 个筹码的底池，约 0.1 个筹码，影响很小。
   另外 5 个 limp 底池试了把上限提到 1000 轮：没达标的 2 个在 320 和 460 轮达标，多花不到 0.1 秒。
   现有设置没有改。

## 限制

- 只覆盖没有锁定对手策略的河牌解。实盘按读牌调整后的解不是均衡，poker_solver 也不能锁定，
  `check_river` 遇到锁定的解会拒绝。`Evaluator` 本身可以给任何策略打分。
- 不含抽水，不含翻牌、转牌和多人底池。
- 只在 Linux 上编译过。CMake 文件支持 MSVC，Windows 上没试。

## 怎么跑

```bash
scripts/build_poker_solver.sh            # 打印 export POKER_SOLVER_BIN=...
export GTOPEN_DIR=../GTOpen
python scripts/cross_check_poker_solver.py --spots 30 --seed 1
python scripts/cross_check_poker_solver.py --spots 12 --seed 2 --trees pokernow,multi_allin
```
