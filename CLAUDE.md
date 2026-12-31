# CLAUDE.md

自适应德州扑克 AI：PokerNow 建议模式（只提示、不点击）+ 对手读牌 + GTOpen 求解。
详细背景在 `README.md` 和 `docs/phase*.md`，这里只写每个会话都要遵守的规则。
`AGENTS.md` 只指向本文件，规则不要写在那边。

## 分支

- **实盘分支是 `claude/project-thread-98ey6t`**，它比 `main` 新。新工作从 98ey6t 拉分支，PR 的 base 也设成
  98ey6t。云端会话默认检出 `main`，开工前先切过来。
- `main` 只用来同步：GitHub 首页和新会话看到的是它。README、CLAUDE.md 或实盘打法变了之后，
  开一个 98ey6t → `main` 的 PR，CI 全绿后用 merge commit 合并。不要删掉 98ey6t，也不要直接往 `main` 提交。
- PR 由 Claude 自己审查，CI 全绿后自己合并，不用逐个问（Ruiqi，2026-12-25）。会改变实盘打法的
  改动除外：合并和更新电脑之前先问 Ruiqi。
- PC 上的建议服务跑在 worktree `apai-work\live-suggest`（检出 98ey6t）。改了代码要
  pull 并重启服务才生效（双击 `start_live_server.cmd`）。

## 开发命令

```bash
uv venv && uv pip install -e ".[dev]"
uv run pytest            # 推送前跑这一条：含 ruff 和下面的规则检查；没有 gto-server 时跳过 GTOpen 测试
```

## 有自动检查的规则

违反时测试或脚本会报错并写明该怎么改，不用另外记。同一个错被纠正第二次，就在
`tests/test_repo_rules.py` 加一条检查，再在这里加一行；能检查的规则不要只写成文字。

| 规则 | 谁来拦 |
| --- | --- |
| 读写文本文件写明 `encoding="utf-8"`（Windows 默认 GBK） | `test_repo_rules.py` |
| 只做建议：代码里没有任何点击网页的途径 | `test_repo_rules.py` |
| 长任务不放 GitHub Actions（每个 job 最多 30 分钟） | `test_repo_rules.py` |
| 代码和规则里提到的文件必须存在；格式过 ruff | `test_repo_rules.py` |
| `docs/` 里每一篇都要能从 `README.md` 和 `README.en.md` 点到 | `test_repo_rules.py` |
| 配对比较的两组：同样的牌、种子、筹码、机器人，而且都跑完 | `compare_runs.py`、`compare_ring.py` 直接停下 |
| 对手建模看不到没亮出的底牌 | `hand_events()` 报错，`test_features.py` |
| gto-server 掉回 CPU | `GTOpenServer` 自动重启（10 分钟最多一次），重启后还在 CPU 会写进日志 |

## Windows / Ruiqi 的电脑

- 运行不在仓库里的 Python 脚本前设 `PYTHONUTF8=1`（自动检查管不到它们）。
- 新电脑（DESKTOP-J5FT3MI，RTX 5070 Ti）根目录 `F:\项目\poker\apai-work\`：
  `live-suggest`（98ey6t worktree，用它的 `.venv`）、`GTOpen\target\release\gto-server.exe`、
  `flop_library*`、`experiments\`，以及各个实验自己的 worktree。旧电脑 `D:\自己瞎搞\poker` 已退役，不再跑长任务。
- `GTOPEN_BIN` 要指向 gto-server.exe。
- Ruiqi 默认用 cmd，不是 PowerShell。Git Bash 里 `schtasks` 的开关要写成 `//run`、`//end`
  （MSYS 会改写 `/run`）。

## 长任务

- 长任务（求解、大样本对战）只在 Ruiqi 的电脑上跑。
- 形式：计划任务 `apai-*` 用 pythonw 跑 `apai-work\run_*.py` 包装脚本（LOW_RAM 看门狗、
  `--resume`、无窗口），`run.log` 最后一行是 `# ALL_DONE` 才算跑完。
- 启动：`schtasks /run /tn apai-<名字>`；暂停：`schtasks /end /tn apai-<名字>`
  （之后 `/run` 会用 `--resume` 从检查点继续）。任务不会在重启后自动恢复。
- 在电脑上开跑、恢复或停止任务之前，先在线程里问 Ruiqi，除非 Ruiqi 已经明确让你这么做。
  例外：测速时可以先停掉其他 `apai-*` 任务（Ruiqi，2026-12-24），测完马上恢复，并告诉它们所属的线程。
- 每个实验用自己的 worktree。任务还在跑时，不要在它的 worktree 里 pull、切分支或改文件：
  `--resume` 重启后会用上新代码，两组就不能比了。
- 内存不够时看门狗会停下任务，过几分钟再续跑。电脑上还有别的大内存程序，开跑前看一眼剩余内存。
- **永远不要按名字杀 gto-server**（`taskkill /im gto-server.exe`、`Stop-Process -Name` 之类）：
  实盘建议服务也用一个 gto-server。只按 PID 或用 `schtasks /end` 停自己的任务。
- 不要改 Ruiqi 电脑上的权限设置（`.claude\settings*.json`），需要时把建议文件交给 Ruiqi 自己放。
- 一局变慢约 3 倍时，先用 `/check-pc` 看 gto-server 是不是一直停在 CPU 上（游戏占着显卡时
  自动重启也救不回来）。

## 实验规则

- **采用新方案的统一标准：配对差值 B − A 的合并均值 > 0，且 95% 置信区间下限 ≥ −20 bb/100，
  没有崩溃。** 否则保留现状，实盘不动。个别实验会预先写明更严的标准：线索是从已有数据里挑出来的，
  或者预计只有几个 bb/100 时，要求整个区间 > 0（河牌全下保护就是这样）；多人桌还要求平均 ≤10 s/决策。
- 规则和对照组在开跑**之前**写进 `docs/phase*.md`，结果出来后在同一文件补「Result」一节，
  写清楚数字、按对手拆分、健康情况和决定。
- 两组用同样的 `--seed`、`--hand-seeds`、`--save-hands`，单挑默认 6 个 `_v3` 机器人
  （`nit_v3,tag_v3,lag_v3,station_v3,maniac_v3,passive_v3`）× 500 副牌 × 两个种子，
  `--from-deck 25`（读牌从第 50 手开始）。流程见 `/ab-test`。
- 对 `_v3`、`odd`、`shift` 的单挑同时报两个分数：`compare_runs.py` 和 `compare_less_luck.py`，**以后者为准**，
  它的误差约为一半（`docs/phase12-low-variance-compare.md`）。
- 机器人有三代：`_v3` 照真人手牌拟合，用它做判断。`_v2` 会弃牌但仍是规则机器人，只用来和以前的结果对照。
  `odd<n>` 打法古怪、`shift<n>` 每 250 手换一种打法，用来考读牌能不能认出新风格（`docs/phase14-gto-start.md`）。
  **不带后缀的旧版不再用来做判断**（Ruiqi，2026-12-24）：它们面对下注几乎不弃牌。
  12 月 24 日之前的结论大多来自旧版，引用时要注明。
- `gto_vs_bots.py` 不写 `--opponents` 时用的还是旧版，`ring_vs_bots.py` 不写 `--lineups` 时用 `_v2`：都要写明。
- 实盘对照组要写全参数：`gto_vs_bots.py` 的默认值不是实盘设置（例如河牌保护默认关闭）。
  单挑 40 到 400bb 的现成一组是 `docs/phase13-trained-read.md` 的「Match」B 组加 `--trust-ramp 200`（2026-12-31 起实盘用它）；
  更深或更浅的筹码是 A 组。
- 验证一个从旧牌里发现的线索要用新牌。`--seed N` 会用掉 N 到 N+5（每个对手一个）。单挑用过的有 0、10、20、30、
  40、43、50、60，新实验从 70 开始，用掉后改这一行。
- `human_v3.json` 的数字变了，之前对 `_v3` 的对战就不能再拿来配对。
- 实盘的默认参数在 `scripts/live_server.py`；新方案通过后才改默认值，并保留关掉它的开关
  （例如 `--no-pf-reads`）。

## 固定规则（不要绕过）

- 只做建议，不替人点击；只用于自己开的、所有人知情的私人桌。
- 不破解验证码 / Cloudflare，不做反检测（不注入 Ruiqi 的 Chrome、不用 stealth）。
- 决策只能用自己的底牌和公开信息；对手建模只能用 `HandHistory.public_view()`。
- 不给有不知情真人的真钱牌局（GGPoker、真钱 WePoker 等）做实时辅助。

## 沟通

Ruiqi 用中文，回复用中文。
