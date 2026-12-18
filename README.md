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

**RUA-Flow** is a real-time execution **harness** for Robot-Use Agents that decouples low-frequency sparse planning from a high-frequency asynchronous control loop. By streaming multi-step macro commands into a safety-gated local queue backed by closed-loop action primitives and compact 3D scene memory, RUA-Flow overlaps reasoning with actuation and cuts end-to-end latency, planner activations, and reasoning token consumption simultaneously.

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

<p align="center"><sub>Left: <code>HexaShell (low)</code> &nbsp;|&nbsp; Right: <code>RUA-Flow (low)</code>. Reconstructed from real event timestamps on a shared wall-clock timeline: frames pause with a <code>THINKING...</code> badge while waiting on the LLM and advance at true step timing during execution. Bottom bars show LLM waiting (amber), acting (blue), and perception overhead (gray).</sub></p>

---

<a id="performance"></a>

## Performance

We evaluate **RUA-Flow** against [HexaShell](https://github.com/HexaFuture/HexaShell) across `low` and `max` reasoning budgets on the 46-task [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) suite using `DeepSeek-V4.1-Flash-1214`. **RUA-Flow** outperforms `HexaShell` in both success rate and efficiency.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmark-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmark-light.png" />
    <img src="assets/benchmark-light.png" alt="RoboDojo 46-Task Benchmark Results" width="100%" />
  </picture>
</p>

<p align="center"><sub>Average time and planner turns are computed over passed tasks; reasoning tokens are averaged over all 46 tasks; ratios compare against <code>HexaShell (max)</code>.</sub></p>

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

Requires **Python 3.11+** (`rua_flow/_vendor/freefall` uses stdlib `tomllib`). Offline tests and the standalone mock server work out of the box with no simulator or GPU. Full RoboDojo evaluation additionally requires sibling checkouts of [HexaShell](https://github.com/HexaFuture/HexaShell) and [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) plus a running **SAM3** perception server (configurable via `HEXASHELL_ROOT`, `ROBODOJO_ROOT`, and `RUA_FLOW_SAM3_URL`).

```bash
# 1. Install package (bundles vendored freefall) or install core deps directly
pip install -e .                 # or: pip install .  /  pip install -r requirements.txt
# pip install -e ".[robodojo]"   # optional: RoboDojo / XPolicyLab bridge deps

# 2. Check environment and run offline unit tests
rua-flow doctor                  # or: python -m rua_flow.cli doctor
python tests/test_core.py

# 3. Start standalone offline mock server and verify health
bash scripts/run_mock.sh
# In another terminal:
curl http://127.0.0.1:18765/api/health
```

To evaluate on **RoboDojo** with a multimodal planner, copy `.env.example` outside the repository (keeping secrets out of git), fill in your endpoint and API key, and launch (note: `run_robodojo.sh` defaults `ACCEPT_EULA=Y` for NVIDIA Isaac Sim, overridable via env; optional `rua_flow/services/valen_server.py` uses `trust_remote_code=True` — load trusted checkpoints only):

```bash
mkdir -p ~/.config/rua-flow
cp .env.example ~/.config/rua-flow/env && chmod 600 ~/.config/rua-flow/env

bash scripts/run_robodojo.sh stack_blocks 0 0   # [TASK] [SEED] [GPU]
bash scripts/run_viewer.sh 7873                 # optional zero-dependency replay viewer
```

<details>
<summary>Repository layout</summary>

```text
rua_flow/                # Core package (planner, async session, skills, perception, safety, CLI, viewer, services, _vendor/freefall)
integrations/robodojo/   # RoboDojo XPolicyLab policy bridge (RUAFlow)
scripts/                 # Launchers (run_mock.sh, run_robodojo.sh, run_viewer.sh, valen_service.sh) & bench_one.py
tests/                   # Offline unit and integration tests (test_core.py)
assets/                  # Visual figures, logos, and rollout comparison GIFs
.env.example             # Environment template
```

</details>

---

<a id="limitations"></a>

## Limitations

**RUA-Flow** is an early research prototype focused on reducing waiting and interaction overhead between planning and execution. Significant room remains to improve real-time reactivity and robustness, which we continue to explore.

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
