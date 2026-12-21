"""CLI entrypoint for headless RUA-Flow: doctor, serve, run, viewer."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import sys
import threading
import urllib.request

from .env import env_opt, env_str
from .paths import FREEFALL_SRC, HEXASHELL_ROOT, ROBODOJO_ROOT, ensure_paths

ensure_paths()


def cmd_doctor(args: argparse.Namespace) -> int:
    print("RUA-Flow Doctor")
    print("=" * 40)
    print(f"Python:         {sys.executable} ({sys.version.split()[0]})")
    if FREEFALL_SRC.is_dir():
        print(f"Freefall src:   {FREEFALL_SRC} (OK)")
    else:
        ff_spec = importlib.util.find_spec("rua_flow._vendor.freefall")
        if ff_spec is not None and ff_spec.origin:
            print(f"Freefall pkg:   {ff_spec.origin} (OK)")
        else:
            print(f"Freefall src:   {FREEFALL_SRC} (MISSING)")
    print(f"HexaShell root: {HEXASHELL_ROOT} ({'OK' if HEXASHELL_ROOT.is_dir() else 'MISSING'})")
    print(f"RoboDojo root:  {ROBODOJO_ROOT} ({'OK' if ROBODOJO_ROOT.is_dir() else 'MISSING'})")
    print(f"SAM3 URL:       {args.sam3_url}")
    try:
        req = urllib.request.Request(f"{args.sam3_url.rstrip('/')}/health")
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        print(f"SAM3 health:    OK (gpu={info.get('gpu')}, mem={info.get('mem_mb')} MiB)")
    except Exception as exc:
        print(f"SAM3 health:    UNAVAILABLE ({exc})")

    print(f"Valen URL:      {args.valen_url}")
    try:
        req = urllib.request.Request(f"{args.valen_url.rstrip('/')}/health")
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        print(f"Valen health:   OK (model={info.get('model')}, alloc={info.get('torch_alloc_mb')} MiB, avg={info.get('avg_latency_ms')} ms)")
    except Exception as exc:
        print(f"Valen health:   UNAVAILABLE ({exc})")

    mods = [
        "hexashell",
        "rua_flow._vendor.freefall.providers",
        "rua_flow._vendor.freefall.decide",
        "rua_flow._vendor.freefall.capture.gate",
        "rua_flow._vendor.freefall.safety.killswitch",
        "httpx",
        "websockets",
        "PIL",
        "numpy",
        "yaml",
        "msgpack",
    ]
    print("Packages:")
    for m in mods:
        ok = importlib.util.find_spec(m) is not None
        print(f"  - {m:<28} {'OK' if ok else 'MISSING'}")

    print("API key env vars present (values hidden):")
    for k in (
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "DEEPSEEK_API_KEY",
        "TYPESAFE_API_KEY",
        "OPENAI_BASE_URL",
        "RUA_FLOW_BASE_URL",
    ):
        print(f"  - {k:<24} {'SET' if os.environ.get(k) else 'unset'}")

    print("Proxy env vars (values hidden):")
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"):
        if os.environ.get(k):
            print(f"  - {k:<24} SET (NOTE: unset for RoboDojo WS / local endpoints)")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .backend import MockRobotBackend
    from .safety import RobotKillSwitch
    from .server import ControlServer
    from .session import RUASession

    if not args.mock:
        print("For RoboDojo, launch via `scripts/run_robodojo.sh` (or pass `--mock` for standalone tabletop mock).", file=sys.stderr)
        return 2

    ks = RobotKillSwitch()
    backend = MockRobotBackend(ks, step_delay_s=args.step_delay, profile=args.profile)
    session = RUASession(
        backend,
        ks,
        provider_spec=args.provider,
        decider_spec=args.decider,
        mode=args.mode,
        base_url=args.base_url,
        reasoning_effort=args.reasoning_effort,
        max_turns=args.max_turns,
        max_seconds=args.max_seconds,
    )
    server = ControlServer(session, host=args.host, port=args.port)
    stop_evt = threading.Event()

    def _on_sig(*_a: object) -> None:
        stop_evt.set()

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)
    server.start_background()
    print(f"[RUA-Flow] Headless mock API listening on {server.url} (profile={backend.profile.name})", flush=True)
    print(
        f"[RUA-Flow] mode={args.mode} provider={args.provider} decider={args.decider} "
        f"max_turns={session.max_turns} max_seconds={int(session.max_seconds)}",
        flush=True,
    )
    try:
        while not stop_evt.is_set():
            stop_evt.wait(0.5)
    finally:
        server.stop()
        session.close()
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    if args.dataset == "robodojo":
        from .backends.robodojo import run_episode

        return run_episode(args)

    from .backends.runner import run_bench_episode

    summary = run_bench_episode(
        bench=args.dataset,
        task=args.task,
        seed=args.seed,
        sim_python=args.python or "",
        env_file=args.env_file,
        egl_device=args.gpu,
        split=args.split,
        sim_socket=args.sim_socket,
        max_root=args.max_root,
        max_manifest=args.max_manifest,
        max_arm=args.max_arm,
        depth=not args.no_depth,
        motion=args.motion if args.motion is not None else "v2",
        sam3_url=args.sam3_url if args.sam3_url is not None else env_str("SAM3_URL", "http://127.0.0.1:18400"),
        provider=args.provider if args.provider is not None else env_str("PROVIDER", "demo"),
        decider=args.decider if args.decider is not None else env_str("DECIDER", "robot-local"),
        base_url=args.base_url if args.base_url is not None else env_opt("BASE_URL"),
        reasoning_effort=args.reasoning_effort,
        mode=args.mode if args.mode is not None else env_str("MODE", "live"),
        max_turns=args.max_turns if args.max_turns is not None else 40,
        max_seconds=args.max_seconds if args.max_seconds is not None else 600.0,
        out_dir=args.out_dir,
        tag=args.tag,
        label=args.label,
    )
    return 0 if summary.get("status") != "error" else 1


def cmd_viewer(args: argparse.Namespace) -> int:
    from .viewer.server import main as viewer_main

    return int(viewer_main(args.viewer_args) or 0)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rua-flow", description="Headless RUA-Flow runtime")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("doctor", help="Check environment, paths, services, and packages")
    d.add_argument("--sam3-url", default=env_str("SAM3_URL", "http://127.0.0.1:18400"))
    d.add_argument("--valen-url", default=env_str("VALEN_URL", "http://127.0.0.1:18310"))
    d.set_defaults(func=cmd_doctor)

    s = sub.add_parser("serve", help="Run standalone mock headless HTTP API")
    s.add_argument("--mock", action="store_true", help="Use offline mock tabletop robot")
    s.add_argument("--profile", default=env_str("PROFILE", "robodojo"), help="Embodiment profile (robodojo, robotwin, libero, robocasa, ...)")
    s.add_argument("--host", default=env_str("HOST", "127.0.0.1"))
    s.add_argument("--port", type=int, default=int(env_str("PORT", "18765")))
    s.add_argument("--mode", choices=("live", "dry-run"), default=env_str("MODE", "live"))
    s.add_argument("--provider", default=env_str("PROVIDER", "demo"))
    s.add_argument("--decider", default=env_str("DECIDER", "robot-local"))
    s.add_argument("--base-url", default=env_opt("BASE_URL"))
    s.add_argument("--reasoning-effort", default=None, help="Chat Completions reasoning_effort (e.g. low); default: $RUA_FLOW_REASONING_EFFORT")
    s.add_argument("--max-turns", type=int, default=None, help="Max planner turns (default: $RUA_FLOW_MAX_TURNS / $HEXASHELL_MAX_TURNS / 100)")
    s.add_argument("--max-seconds", type=float, default=None, help="Max planner seconds (default: $RUA_FLOW_MAX_SECONDS / $HEXASHELL_BUDGET_S / 5400)")
    s.add_argument("--step-delay", type=float, default=0.12)
    s.set_defaults(func=cmd_serve)

    datasets = ("robodojo", "robocasa", "libero", "liberopro2", "liberomax", "robotwin")
    run = sub.add_parser("run", help="Run one task in a simulator")
    run.add_argument("--dataset", required=True, type=str.lower, choices=datasets, help="Evaluation suite")
    run.add_argument("--task", required=True, help="Benchmark task name (or case_id for liberomax)")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--python", help="Simulator Python executable (RoboDojo: <conda-env>/bin/python)")
    run.add_argument("--env-file", help="Trusted shell config for the simulator or the RoboDojo launcher")
    run.add_argument("--gpu", help="GPU index for EGL rendering or RoboDojo simulation and policy")
    run.add_argument("--split", default=None, help="RoboCasa split (pretrain50 or pretrain)")
    run.add_argument("--sim-socket", default=None, help="Warm HexaShell simulator daemon unix socket")
    run.add_argument("--max-root", default=None, help="LIBERO-MAX repo root (default: $HEXASHELL_LIBEROMAX_ROOT)")
    run.add_argument("--max-manifest", default=None, help="Optional LIBERO-MAX manifest json path")
    run.add_argument("--max-arm", default="control", choices=("control", "intervention"), help="LIBERO-MAX arm (default: control)")
    run.add_argument("--no-depth", action="store_true", help="Disable depth rendering (for RGB-only RoboTwin/LIBERO-Pro 2.0)")
    run.add_argument("--motion", help="Motion speed profile (default: v2)")
    run.add_argument("--sam3-url")
    run.add_argument("--provider")
    run.add_argument("--decider")
    run.add_argument("--base-url")
    run.add_argument("--reasoning-effort")
    run.add_argument("--mode", choices=("live", "dry-run"))
    run.add_argument("--max-turns", type=int, help="Planner turn limit (default: 40, RoboDojo: 100)")
    run.add_argument("--max-seconds", type=float, help="Planner time limit (default: 600, RoboDojo: 5400)")
    run.add_argument("--out-dir", default=None, help="Output directory for summary, events, and traces")
    run.add_argument("--tag", default=None, help="Artifact filename prefix inside --out-dir")
    run.add_argument("--label", default=None, help="Summary label")
    dojo = run.add_argument_group("RoboDojo")
    dojo.add_argument("--port", type=int, help="Control server port (0 selects a free port)")
    dojo.add_argument("--boot-timeout", type=float, help="Seconds to wait for the simulator (default: 300)")
    dojo.add_argument("--policy-env", help="Policy Conda environment name or path (default: $POLICY_ENV or hexashell)")
    run.set_defaults(func=cmd_run)

    v = sub.add_parser("viewer", help="Launch zero-dependency trajectory replay & compare server")
    v.add_argument("viewer_args", nargs=argparse.REMAINDER, help="Flags forwarded to rua_flow.viewer.server")
    v.set_defaults(func=cmd_viewer)

    args = p.parse_args(argv)
    if args.cmd == "run":
        if args.dataset == "robodojo":
            if (args.sim_socket or args.split or args.max_root or args.max_manifest
                    or args.max_arm != "control" or args.no_depth):
                run.error("simulator socket, split, LIBERO-MAX and depth flags do not apply to RoboDojo")
            from .backends.robodojo import LaunchError

            try:
                return cmd_run(args)
            except LaunchError as exc:
                run.error(str(exc))
        elif args.port is not None or args.boot_timeout is not None or args.policy_env is not None:
            run.error("--port, --boot-timeout and --policy-env require --dataset robodojo")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
