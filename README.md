<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.png" />
  <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.png" />
  <img src="assets/hero-light.png" alt="RUA-Flow: A Fast, Real-Time Harness for Robot-Use Agents" width="100%" />
</picture>

<h3>RUA-Flow: A Fast, Real-Time Harness for Robot-Use Agents</h3>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-1e293b?style=flat-square&labelColor=0f172a" alt="License: Apache 2.0" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-1d4ed8?style=flat-square&labelColor=0f172a" alt="Python 3.11+" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Version-v0.1.0-334155?style=flat-square&labelColor=0f172a" alt="Version: v0.1.0" /></a>
  <a href="README_zh.md"><img src="https://img.shields.io/badge/Docs-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-475569?style=flat-square&labelColor=0f172a" alt="简体中文" /></a>
</p>

<p>
  <a href="#demos">Demos</a> &nbsp;·&nbsp;
  <a href="#performance">Performance</a> &nbsp;·&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#limitations">Limitations</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

</div>

---

**RUA-Flow** is a real-time execution **harness** for Robot-Use Agents. It decouples sparse, low-frequency planning from high-frequency asynchronous control. As the model streams its output, RUA-Flow sends multi-step commands to a local queue with safety checks. Together with closed-loop action primitives and compact 3D scene memory, this lets the robot act while the model plans its next steps. The overlap reduces end-to-end latency, the number of planning turns, and reasoning token use.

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

<p align="center"><sub><code>HexaShell (low)</code> on the left &nbsp;|&nbsp; <code>RUA-Flow (low)</code> on the right. We synchronized both replays on a shared wall-clock timeline using recorded event timestamps. Each view freezes and displays <code>THINKING...</code> while waiting for the model, then advances at the recorded pace of each action. The bars below show time spent waiting for the model (amber), executing actions (blue), and processing observations (gray).</sub></p>

---

<a id="performance"></a>

## Performance

We compared **RUA-Flow** with [HexaShell](https://github.com/HexaFuture/HexaShell) on the 46-task [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) suite using `DeepSeek-V4.1-Flash-1214`. We used the `low` reasoning budget for RUA-Flow and tested HexaShell with both `low` and `max`. In this comparison, **RUA-Flow** achieved a higher success rate and ran more efficiently.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmark-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmark-light.png" />
    <img src="assets/benchmark-light.png" alt="RoboDojo 46-Task Benchmark Results" width="100%" />
  </picture>
</p>

<p align="center"><sub>We averaged execution time and planning turns over successful tasks, and reasoning tokens over all 46 tasks. All ratios use <code>HexaShell (max)</code> as the baseline.</sub></p>

---

<a id="architecture"></a>

## Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.png" />
    <img src="assets/architecture-light.png" alt="RUA-Flow Architecture" width="100%" />
  </picture>
</p>

- **Sparse Planner**: Wakes only to plan or revise sub-goals, emitting multiple concise commands within a bounded thinking budget to avoid per-step round-trips and stalls.
- **Async Runtime**: Incrementally parses and dispatches commands as tokens stream in, overlapping thinking with execution; checks safety before each action and aborts the queue to replan on failure.
- **Action Primitives**: Encapsulates frequent composite skills with state-feedback local adjustment and retry, while keeping low-level primitives available for non-standard maneuvers.
- **Scene State**: Distills observations into compact 3D grounding and short memory fed back to the planner, preventing unnecessary context growth.

---

<a id="quick-start"></a>

## Quick Start

### 1. Run an evaluation

Set up Python 3.11+, [HexaShell](https://github.com/HexaFuture/HexaShell), SAM3, and the simulator for your chosen benchmark.

```bash
pip install -e ".[robodojo]"
rua-flow run --dataset robodojo --task stack_blocks --gpu 0
rua-flow run --dataset robocasa --task CloseFridge --gpu 0
rua-flow run --dataset libero --task libero_goal_swap_t3 --gpu 0
```

Set the path to the simulator's Python interpreter as shown in [`.env.example`](.env.example), or pass it with `--python`. See `rua-flow run --help` for all datasets and options.

### 2. Extend RUA-Flow

- To replace the default `demo` provider, export the model settings in [`.env.example`](.env.example). To add a skill, use [`pick`](rua_flow/skills/pick_place.py) as a template and [register the skill](rua_flow/skills/__init__.py).
- Register robot profiles in [profiles.py](rua_flow/profiles.py). To add a benchmark, implement support in the [HexaShell backend](rua_flow/backends/hexashell_bench.py) and add it to the [CLI](rua_flow/cli.py) choices for `--dataset`.

<details>
<summary>Repository layout</summary>

```text
rua_flow/                # Core package
integrations/robodojo/   # RoboDojo XPolicyLab policy bridge (RUAFlow)
scripts/                 # Launchers (run_mock.sh, run_robodojo.sh, run_viewer.sh, valen_service.sh) and bench_one.py
tests/                   # Offline unit and integration tests (test_core.py)
assets/                  # Figures, logos, and comparison GIFs
.env.example             # Environment variable template
```

</details>

---

<a id="limitations"></a>

## Limitations

**RUA-Flow** is an early research prototype. Our current focus is reducing delays and communication overhead between planning and execution. Real-time responsiveness still needs improvement and remains a focus of our work.

---

<a id="citation"></a>

## Citation

```bibtex
@software{robosova2026ruaflow,
  title   = {RUA-Flow: A Fast, Real-Time Harness for Robot-Use Agents},
  author  = {{RoboSova-Team}},
  year    = {2026},
  url     = {https://github.com/RoboSova-Team/RUA-Flow},
  license = {Apache-2.0}
}
```

## Acknowledgements & License

Released under the **Apache License 2.0** ([LICENSE](LICENSE), [NOTICE](NOTICE)). Thanks to [freefall](https://github.com/walidboulanouar/freefall), [open-skydive](https://github.com/Valen-Team/open-skydive), [HexaShell](https://github.com/HexaFuture/HexaShell), [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo), and all contributors.
