# Phase 1 技术选型（摘要）

完整报告：<https://claude.ai/artifact/VhHbZnGyX2wwMbP37p9LB4>（2026-11-25，含实测数据与来源）。

| 项目 | 协议 | 结论 | 在本仓库中的角色 |
| --- | --- | --- | --- |
| GTOpen | Apache-2.0 | 采用（锁定 commit） | GTO Solver、节点锁定、RNR 安全剥削（Phase 3/5） |
| OpenSpiel | Apache-2.0 | 采用 | CFR 系列算法、可剥削度；`tests/test_differential_openspiel.py` 用它交叉验证规则 |
| PokerKit | MIT | 采用 | 规则引擎（`src/apai/env/table.py`） |
| pokernow-live-tracker | MIT | 复用解析/统计 | Phase 4 的数据导入与特征起点 |
| TexasSolver | AGPL-3.0 | 仅交叉验证 | 独立进程运行，不链接进本仓库 |
| poker-cfr | BSD-2 | 仅参考 | 推/弃牌表 |
| RLCard | MIT | 不采用 | Python 3.12+ 无法导入，动作只有 5 种 |
| Zehmosu/PokerNow | MIT | 不采用 | 无法导入；PokerNow 适配器自写，仅用于授权私人桌 |

## 用户确认的参数（2026-11-25）

- 盲注 1/2，后手 200–1000（100–500bb），单挑、6 人、9 人桌都要支持。
- 有 NVIDIA GPU，可用于批量生成策略库。
- 需要 PokerNow 接入：只用于用户自己开、所有玩家知情同意的私人桌，默认关闭。

## 合规边界

PokerNow 服务条款（2024-11-02 版）禁止抓取、逆向工程和收集其他用户信息。Phase 1 时只计划读取桌主导出的
日志；2026-12-02 起 Ruiqi 选择加入建议模式。现行规则见 `CLAUDE.md`「固定规则」。
