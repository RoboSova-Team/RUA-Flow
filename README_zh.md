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

### 1. 运行评测

准备 Python 3.11+、[HexaShell](https://github.com/HexaFuture/HexaShell)、SAM3 和对应的仿真环境。

```bash
pip install -e ".[robodojo]"
rua-flow run --dataset robodojo --task stack_blocks --gpu 0
rua-flow run --dataset robocasa --task CloseFridge --gpu 0
rua-flow run --dataset libero --task libero_goal_swap_t3 --gpu 0
```

按 [`.env.example`](.env.example) 设置仿真环境的 Python 路径，或用 `--python` 指定。更多数据集与参数见 `rua-flow run --help`。

### 2. 扩展

- 按 [`.env.example`](.env.example) 导出模型变量，替换默认的 `demo`。参考 [`pick`](rua_flow/skills/pick_place.py) 编写并[注册技能](rua_flow/skills/__init__.py)。
- 在 [profiles.py](rua_flow/profiles.py) 注册机器人配置，在 [HexaShell 后端](rua_flow/backends/hexashell_bench.py) 接入新基准并更新 [CLI](rua_flow/cli.py) 的 `--dataset` 选项。

<details>
<summary>目录结构</summary>

```text
rua_flow/                # 核心包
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
