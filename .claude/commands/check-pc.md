---
description: 检查 Ruiqi 电脑上的长任务：计划任务状态、GPU 是否掉回 CPU、run.log 是否 ALL_DONE
argument-hint: [任务名或实验名，可选，例如 apai-ring6-r6]
---

检查对象：$ARGUMENTS（为空就查所有 `apai-*` 任务）

**只读检查**：不开、不停任何任务，不杀进程，不改文件。发现问题告诉 Ruiqi 并给出建议的命令，
等 Ruiqi 同意再动手。在 Windows 上用 cmd 语法；Git Bash 里 `schtasks` 开关写成 `//query`。

1. **任务状态**
   `schtasks /query /fo LIST /v /tn <任务名>`，没给名字就
   `schtasks /query /fo csv /v | findstr /i apai-`。
   报告每个任务的状态（Running / Ready / Disabled）、上次运行时间、上次结果。

2. **run.log**
   在 `F:\项目\poker\apai-work\experiments\<实验名>\` 下找 `run.log` / `run-s*.log`，
   读最后 20 行（UTF-8）。最后一行是 `# ALL_DONE` 才算跑完；否则报告最后一条进度
   （当前对手、手数或副牌数）、有没有 LOW_RAM / 重试 / 报错，并按最近的速度估算剩余时间。
   结果文件 `<tag>.<opponent>.partial.json` 的修改时间可以看出是否还在前进。

3. **GPU 是否掉回 CPU**
   - `nvidia-smi`：看 gto-server.exe 是否在 GPU 进程列表里、显存和利用率。
   - 找 gto-server 的端口：`tasklist /fi "imagename eq gto-server.exe"` 拿 PID，
     再 `netstat -ano | findstr LISTENING | findstr <PID>`。注意其中一个属于实盘建议服务。
   - 对每个端口 `curl -s http://127.0.0.1:<端口>/api/status`：
     `"gpu": false` 且 `gpu_note` 里有 `CUDA_ERROR`（常见 `CUDA_ERROR_ALREADY_MAPPED`）
     就是掉回了 CPU。`GTOpenServer` 会在下一次求解前自动重启它，10 分钟最多一次；日志里有
     `on the CPU again right after a restart` 说明重启没用，多半是游戏或别的任务占着显卡。
   - 占用结束后还没恢复，才手动修（要 Ruiqi 同意）：`schtasks /end /tn <任务>` 再
     `schtasks /run /tn <任务>`，会用 `--resume` 续跑。**永远不要按名字杀 gto-server。**

4. **汇报**（中文，几句话）：每个任务在跑 / 已完成 / 停了，GPU 正常与否，预计何时完成，
   以及需要 Ruiqi 做什么（如果有）。
