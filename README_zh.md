<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.png" />
  <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.png" />
  <img src="assets/hero-light.png" alt="RUA-Flow：面向 Robot-Use Agent 的高速实时执行框架" width="100%" />
</picture>

<h3>RUA-Flow：面向 Robot-Use Agent 的高速实时执行框架</h3>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-1e293b?style=flat-square&labelColor=0f172a" alt="License: Apache 2.0" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-1d4ed8?style=flat-square&labelColor=0f172a" alt="Python 3.11+" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Version-v0.1.0-334155?style=flat-square&labelColor=0f172a" alt="Version: v0.1.0" /></a>
  <a href="README.md"><img src="https://img.shields.io/badge/Docs-English-475569?style=flat-square&labelColor=0f172a" alt="English" /></a>
</p>

<p>
  <a href="#demos">效果演示</a> &nbsp;·&nbsp;
  <a href="#性能">性能</a> &nbsp;·&nbsp;
  <a href="#框架">框架</a> &nbsp;·&nbsp;
  <a href="#快速开始">快速开始</a> &nbsp;·&nbsp;
  <a href="#局限性">局限性</a> &nbsp;·&nbsp;
  <a href="#引用">引用</a>
</p>

</div>

---

**RUA-Flow** 是一个面向 Robot-Use Agent 的实时执行 **harness**，将低频稀疏规划与高频异步控制解耦。通过边流式输出边向带安全门控的本地队列派发多步指令，并结合闭环动作原语与紧凑的 3D 场景记忆，RUA-Flow 实现了思考与执行重叠，同时降低端到端耗时、规划轮数与推理 Token 消耗。

<a id="demos"></a>

<table align="center" width="100%">
  <tr>
    <td align="center" width="50%">
      <img src="assets/cases/cmp_stack_blocks.gif" alt="Stack Blocks: HexaShell (low) vs RUA-Flow (low)" width="100%" /><br/>
      <b>Stack Blocks</b>
    </td>
    <td align="center" width="50%">
      <img src="assets/cases/cmp_match_and_pick.gif" alt="Match and Pick (Conveyor): HexaShell (low) vs RUA-Flow (low)" width="100%" /><br/>
      <b>Match &amp; Pick (Conveyor)</b>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/cases/cmp_fold_clothes.gif" alt="Fold Clothes (Random): HexaShell (low) vs RUA-Flow (low)" width="100%" /><br/>
      <b>Fold Clothes (Random)</b>
    </td>
    <td align="center" width="50%">
      <img src="assets/cases/cmp_swap_blocks.gif" alt="Swap Blocks: HexaShell (low) vs RUA-Flow (low)" width="100%" /><br/>
      <b>Swap Blocks</b>
    </td>
  </tr>
</table>

<p align="center"><sub>左：<code>HexaShell (low)</code> &nbsp;|&nbsp; 右：<code>RUA-Flow (low)</code>。根据双边真实事件时间戳重建，全程共享同一墙钟时间轴：模型思考等待期间画面定格并标注 <code>THINKING...</code>，执行时按真实步进同步推进；底部色条分别表示思考等待（琥珀）、动作执行（蓝）与感知开销（灰）。</sub></p>

---

<a id="性能"></a>

## 性能

我们使用 `DeepSeek-V4.1-Flash-1214` 在 [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) 46 题评测集上，将 **RUA-Flow** 与 [HexaShell](https://github.com/HexaFuture/HexaShell) 在不同推理预算（`low` / `max`）下进行对比。结果显示，**RUA-Flow** 在成功率与效率上均超越 `HexaShell`。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmark-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmark-light.png" />
    <img src="assets/benchmark-light.png" alt="RoboDojo 46 题评测结果" width="100%" />
  </picture>
</p>

<p align="center"><sub>平均耗时与规划轮数按成功题统计，推理 Token 按全部 46 题统计；倍率以 <code>HexaShell (max)</code> 为基准。</sub></p>

---

<a id="框架"></a>

## 框架

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.png" />
    <img src="assets/architecture-light.png" alt="RUA-Flow 架构" width="100%" />
  </picture>
</p>

- **Sparse Planner（稀疏规划）**：仅在制定或更新子目标时唤醒，在有界思考预算内一次输出多步简洁指令，避免每步往返与长思考阻塞。
- **Async Runtime（流式调度）**：边流式输出边解析派发，实现思考与执行重叠；执行前完成安全校验，异常时立即中止队列并重规划。
- **Action Primitives（动作原语）**：将高频复合动作封装为原语序列，结合状态反馈完成局部微调与重试；同时保留底层原语应对非标准动作。
- **Scene State（场景状态）**：将观测整理为紧凑的 3D 定位与简短记忆回传给 Planner，避免冗余上下文堆积。

---

<a id="快速开始"></a>

## 快速开始

需要 **Python 3.11+**（内置的 `rua_flow/_vendor/freefall` 依赖标准库 `tomllib`）。离线单元测试与独立 mock 服务开箱即用，无需仿真器与 GPU；在 **RoboDojo** 上运行完整仿真评测还需在同级目录准备 [HexaShell](https://github.com/HexaFuture/HexaShell)、[RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) 以及运行中的 **SAM3** 感知服务（可通过 `HEXASHELL_ROOT`、`ROBODOJO_ROOT`、`RUA_FLOW_SAM3_URL` 覆盖路径）。

```bash
# 1. 安装包（会自动打包内置的 freefall），或直接安装核心依赖
pip install -e .                 # 或：pip install . / pip install -r requirements.txt
# pip install -e ".[robodojo]"   # 可选：包含 RoboDojo / XPolicyLab 桥接依赖

# 2. 检查环境并运行离线单元测试
rua-flow doctor                  # 或：python -m rua_flow.cli doctor
python tests/test_core.py

# 3. 启动独立离线 mock 服务并验证健康检查
bash scripts/run_mock.sh
# 另开终端验证：
curl http://127.0.0.1:18765/api/health
```

如需接入多模态大模型在 **RoboDojo** 上评测，请先将 `.env.example` 复制到仓库外部（避免密钥进入 git），填入接口地址与 API Key 后启动（注：`run_robodojo.sh` 默认设置 NVIDIA Isaac Sim `ACCEPT_EULA=Y`，可通过环境变量覆盖；可选的 `rua_flow/services/valen_server.py` 需启用 `trust_remote_code=True`，请仅加载可信权重）：

```bash
mkdir -p ~/.config/rua-flow
cp .env.example ~/.config/rua-flow/env && chmod 600 ~/.config/rua-flow/env

bash scripts/run_robodojo.sh stack_blocks 0 0   # [TASK] [SEED] [GPU]
bash scripts/run_viewer.sh 7873                 # 可选：零依赖轨迹回放页面
```

<details>
<summary>目录结构</summary>

```text
rua_flow/                # 核心包（Planner、异步会话、动作原语、感知、安全校验、CLI、回放器、服务与内置 freefall）
integrations/robodojo/   # RoboDojo XPolicyLab 策略桥接（RUAFlow）
scripts/                 # 启动脚本（run_mock.sh、run_robodojo.sh、run_viewer.sh、valen_service.sh）与 bench_one.py
tests/                   # 离线单元与集成测试（test_core.py）
assets/                  # 视觉图表、Logo 与效果对比 GIF
.env.example             # 环境变量模板
```

</details>

---

<a id="局限性"></a>

## 局限性

**RUA-Flow** 仍处于早期研究原型阶段，当前主要聚焦于削减规划与执行之间的等待与交互开销；在实时性等方面仍有较大提升空间，我们将持续致力于这一方向的探索与优化。

---

<a id="引用"></a>

## 引用

```bibtex
@software{robosova2026ruaflow,
  title   = {RUA-Flow: A Fast, Real-Time Harness for Robot-Use Agents},
  author  = {{RoboSova-Team}},
  year    = {2026},
  url     = {https://github.com/RoboSova-Team/RUA-Flow},
  license = {Apache-2.0}
}
```

## 致谢与许可

本项目采用 **Apache License 2.0** 开源（[LICENSE](LICENSE)、[NOTICE](NOTICE)）。感谢 [freefall](https://github.com/walidboulanouar/freefall)、[open-skydive](https://github.com/Valen-Team/open-skydive)、[HexaShell](https://github.com/HexaFuture/HexaShell)、[RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) 及所有贡献者。
