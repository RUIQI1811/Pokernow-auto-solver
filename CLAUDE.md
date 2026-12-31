# CLAUDE.md

自适应德州扑克 AI：PokerNow 建议模式（只提示、不点击）+ 对手读牌 + GTOpen 求解。
能自动检查的规则都在测试和脚本里，违反时会报错并写明怎么改；这里只写查不出来的。
同一个错被纠正第二次，就加一条检查（`tests/test_repo_rules.py`），不要在这里加文字。

## 固定规则（不要绕过）

- 只做建议，不替人点击；只用于自己开的、所有人知情的私人桌。
- 不给有不知情真人的真钱牌局（GGPoker、真钱 WePoker 等）做实时辅助。
- 不破解验证码 / Cloudflare，不做反检测。

## 分支和 PR

- 从实盘分支 `claude/project-thread-98ey6t` 拉新分支，PR 也合回它（它比 `main` 新，不要删）。
  README、CLAUDE.md 或实盘打法变了之后，再用 merge commit 把它合进 `main`。
- 推送前跑 `uv run pytest`。PR 自己审查，CI 全绿后自己合并（Ruiqi，2026-12-25）。
  会改变实盘打法的除外：合并和更新电脑之前先问 Ruiqi。

## Ruiqi 的电脑（`F:\项目\poker\apai-work\`）

- 长任务只在这里跑。开跑、恢复或停止任务之前先在线程里问 Ruiqi，除非 Ruiqi 已经明确让你做。
  例外：测速时可以先停掉其他 `apai-*` 任务（Ruiqi，2026-12-24），测完马上恢复，并告诉它们所属的线程。
- 每个实验用自己的 worktree，任务还在跑时不要动它：`--resume` 会用上新代码，两组就不能比了。
- **永远不要按名字杀 gto-server**：实盘建议服务也用一个。只按 PID 或用 `schtasks /end` 停自己的任务。
- 不要改电脑上的权限设置（`.claude\settings*.json`），需要时把建议文件交给 Ruiqi 自己放。
- 实盘跑在 `live-suggest`（检出 98ey6t），拉取后双击 `start_live_server.cmd` 重启才生效。
- 给 Ruiqi 的命令用 cmd 语法。Git Bash 里 `schtasks` 的开关写成 `//run`、`//end`。
  运行不在仓库里的 Python 脚本前设 `PYTHONUTF8=1`。

## 对战

- 流程见 `/ab-test`，进度和 GPU 见 `/check-pc`。
- `gto_vs_bots.py --agent live` 就是实盘设置，做对照组。不带后缀的旧机器人几乎不弃牌，2026 年 12 月 24 日之前的
  结论大多来自它们，引用时要注明。

用中文回复 Ruiqi。
