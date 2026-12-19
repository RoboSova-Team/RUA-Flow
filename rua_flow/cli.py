"""CLI entrypoint for headless RUA-Flow: doctor, serve, bench, viewer."""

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
        ff_spec = importlib.util.find_spec("freefall")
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
        "freefall.providers",
        "freefall.decide",
        "freefall.capture.gate",
        "freefall.safety.killswitch",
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


def cmd_bench(args: argparse.Namespace) -> int:
    from .backends.runner import run_bench_episode

    summary = run_bench_episode(
        bench=args.bench,
        task=args.task,
        seed=args.seed,
        sim_python=args.python or "",
        env_file=args.env_file,
        egl_device=args.egl,
        split=args.split,
        sim_socket=args.sim_socket,
        max_root=args.max_root,
        max_manifest=args.max_manifest,
        max_arm=args.max_arm,
        depth=not args.no_depth,
        motion=args.motion,
        sam3_url=args.sam3_url,
        provider=args.provider,
        decider=args.decider,
        base_url=args.base_url,
        reasoning_effort=args.reasoning_effort,
        mode=args.mode,
        max_turns=args.max_turns,
        max_seconds=args.max_seconds,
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

    b = sub.add_parser("bench", help="Run a headless RUA-Flow episode on a HexaShell benchmark (libero, liberopro2, liberomax, robocasa, robotwin)")
    b.add_argument("--bench", required=True, choices=("libero", "liberopro2", "liberomax", "robocasa", "robotwin"))
    b.add_argument("--task", required=True, help="Benchmark task name (or case_id for liberomax)")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--python", default=None, help="Benchmark simulator Python executable (default: $HEXASHELL_<BENCH>_PYTHON)")
    b.add_argument("--env-file", default=None, help="Shell env file exported into simulator server (default: $HEXASHELL_<BENCH>_ENV)")
    b.add_argument("--egl", default=None, help="GPU index for EGL rendering (default: $HEXASHELL_EGL_DEVICE)")
    b.add_argument("--split", default=None, help="RoboCasa split (pretrain50 or pretrain)")
    b.add_argument("--sim-socket", default=None, help="Warm HexaShell simulator daemon unix socket")
    b.add_argument("--max-root", default=None, help="LIBERO-MAX repo root (default: $HEXASHELL_LIBEROMAX_ROOT)")
    b.add_argument("--max-manifest", default=None, help="Optional LIBERO-MAX manifest json path")
    b.add_argument("--max-arm", default="control", choices=("control", "intervention"), help="LIBERO-MAX arm (default: control)")
    b.add_argument("--no-depth", action="store_true", help="Disable depth rendering (for RGB-only RoboTwin/LIBERO-Pro 2.0)")
    b.add_argument("--motion", default="v2", help="Motion speed profile for dual-arm RoboTwin (default: v2)")
    b.add_argument("--sam3-url", default=env_str("SAM3_URL", "http://127.0.0.1:18300"))
    b.add_argument("--provider", default=env_str("PROVIDER", "demo"))
    b.add_argument("--decider", default=env_str("DECIDER", "robot-local"))
    b.add_argument("--base-url", default=env_opt("BASE_URL"))
    b.add_argument("--reasoning-effort", default=None)
    b.add_argument("--mode", choices=("live", "dry-run"), default=env_str("MODE", "live"))
    b.add_argument("--max-turns", type=int, default=40)
    b.add_argument("--max-seconds", type=float, default=600.0)
    b.add_argument("--out-dir", default=None, help="Output directory for summary, events, and traces")
    b.add_argument("--tag", default=None, help="Artifact filename prefix inside --out-dir")
    b.add_argument("--label", default=None, help="Summary label")
    b.set_defaults(func=cmd_bench)

    v = sub.add_parser("viewer", help="Launch zero-dependency trajectory replay & compare server")
    v.add_argument("viewer_args", nargs=argparse.REMAINDER, help="Flags forwarded to rua_flow.viewer.server")
    v.set_defaults(func=cmd_viewer)

    args = p.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
