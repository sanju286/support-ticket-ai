"""Single-command launcher for the whole system.

    python run.py            # ingest (if needed) + API + UI, then open the browser
    python run.py api        # API only  (http://127.0.0.1:8000/docs)
    python run.py ui         # UI only   (http://127.0.0.1:8501)
    python run.py ingest     # rebuild the SQLite database and print a data-quality report

The assessment requires the system to start with one command; this is it. It has
no Docker dependency, so the evaluator needs nothing beyond `pip install -r
requirements.txt` and a Python interpreter.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
UI_SCRIPT = PROJECT_ROOT / "ui" / "streamlit_app.py"

HOST = os.environ.get("API_HOST", "127.0.0.1")
API_PORT = int(os.environ.get("API_PORT", "8000"))
UI_PORT = int(os.environ.get("UI_PORT", "8501"))

# Console output stays pure ASCII: a redirected stream on Windows defaults to
# cp1252/cp437, where characters such as an arrow raise UnicodeEncodeError and
# would kill the launcher. "errors=replace" is belt-and-braces for anything that
# slips through from a third-party library.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except (AttributeError, OSError, ValueError):
        pass

BANNER = r"""
  ____                       _     _____ _ _      _      _____       _   _
 / ___| _   _ _ __  _ __  ___| |_  |_   _(_) ___| | __ |_   _|__ __| |_(_) ___
 \___ \| | | | '_ \| '_ \/ __| __|   | | | |/ __| |/ /   | |/ _ \/ _` | |/ _ \
  ___) | |_| | |_) | |_) \__ \ |_    | | | | (__|   <    | |  __/ (_| | |  __/
 |____/ \__,_| .__/| .__/|___/\__|   |_| |_|\___|_|\_\   |_|\___|\__,_|_|\___|
             |_|   |_|
  Support Ticket Intelligence - LLM-powered analytics over 500 support tickets
"""


def _python_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTHONPATH", str(PROJECT_ROOT))
    cd = str(PROJECT_ROOT)
    if env.get("PYTHONPATH") and cd not in env["PYTHONPATH"]:
        env["PYTHONPATH"] = cd + os.pathsep + env["PYTHONPATH"]
    return env


def _spawn(args: list[str], label: str) -> subprocess.Popen:
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    process = subprocess.Popen(
        args,
        cwd=str(PROJECT_ROOT),
        env=_python_env(),
        creationflags=creationflags,
    )
    print(f"  -> {label} started (pid {process.pid})")
    return process


def _wait_for_api(timeout: float = 60.0) -> bool:
    """Poll /health until the API answers or we give up."""
    import urllib.error
    import urllib.request

    url = f"http://{HOST}:{API_PORT}/health"
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return True
        except (urllib.error.URLError, ConnectionError, OSError):
            time.sleep(0.7)
    return False


def _shutdown(processes: list[subprocess.Popen]) -> None:
    for process in processes:
        if process.poll() is not None:
            continue
        try:
            if os.name == "nt":
                process.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                process.terminate()
        except Exception:
            process.terminate()
    for process in processes:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


def _port_in_use(host: str, port: int) -> bool:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)
        return sock.connect_ex((host, port)) == 0


def _require_free_port(port: int, env_var: str) -> bool:
    """Fail fast with an actionable message instead of a uvicorn bind error."""
    if not _port_in_use(HOST, port):
        return True
    print(f"  ! Port {port} on {HOST} is already in use.")
    print("    Stop the other process, or pick a different port. For example:")
    print(f'      PowerShell:  $env:{env_var}="{port + 100}"; python run.py')
    print(f'      bash:        {env_var}={port + 100} python run.py')
    return False


def command_ingest() -> int:
    from src.ingest import build_database

    report = build_database(force=True)
    print()
    print(f"  source      : {report.source}")
    print(f"  rows in/out : {report.rows_in} / {report.rows_out}")
    print(f"  as-of       : {report.as_of}")
    print(f"  rebuilt     : {report.rebuilt}")
    print(f"  duration    : {report.duration_ms} ms")
    if report.issues:
        print("  data quality:")
        for issue in report.issues:
            print(f"    - [{issue.severity}] {issue.check} x{issue.count}: {issue.detail}")
    else:
        print("  data quality: no issues found")
    return 0


def command_api() -> int:
    if not _require_free_port(API_PORT, "API_PORT"):
        return 2
    args = [
        sys.executable,
        "-m",
        "uvicorn",
        "src.api:app",
        "--host",
        HOST,
        "--port",
        str(API_PORT),
        "--reload",
    ]
    print(f"  API   -> http://{HOST}:{API_PORT}/docs")
    return subprocess.call(args, cwd=str(PROJECT_ROOT), env=_python_env())


def command_ui() -> int:
    if not _require_free_port(UI_PORT, "UI_PORT"):
        return 2
    args = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(UI_SCRIPT),
        "--server.port",
        str(UI_PORT),
        "--server.address",
        HOST,
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
        "--theme.base",
        "light",
    ]
    print(f"  UI    -> http://{HOST}:{UI_PORT}")
    return subprocess.call(args, cwd=str(PROJECT_ROOT), env=_python_env())


def command_all(open_browser: bool = True) -> int:
    print(BANNER)
    if not _require_free_port(API_PORT, "API_PORT"):
        return 2
    if not _require_free_port(UI_PORT, "UI_PORT"):
        return 2
    print("  Preparing dataset...")
    try:
        from src.ingest import ensure_database

        report = ensure_database()
        print(f"  -> {report.rows_out} tickets indexed (as of {report.as_of})")
    except Exception as exc:
        print(f"  ! Ingest failed: {exc}")
        print("  ! Place support_tickets.csv (or the .xlsx) in ./data/ and retry.")
        return 1

    processes: list[subprocess.Popen] = []
    try:
        print("\n  Starting services...")
        processes.append(
            _spawn(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "src.api:app",
                    "--host",
                    HOST,
                    "--port",
                    str(API_PORT),
                    "--log-level",
                    "info",
                ],
                "API",
            )
        )

        if not _wait_for_api():
            print("  ! API did not become healthy in time; check the log above.")
            _shutdown(processes)
            return 1

        processes.append(
            _spawn(
                [
                    sys.executable,
                    "-m",
                    "streamlit",
                    "run",
                    str(UI_SCRIPT),
                    "--server.port",
                    str(UI_PORT),
                    "--server.address",
                    HOST,
                    "--server.headless",
                    "true",
                    "--browser.gatherUsageStats",
                    "false",
                ],
                "UI",
            )
        )

        api_url = f"http://{HOST}:{API_PORT}/docs"
        ui_url = f"http://{HOST}:{UI_PORT}"
        print()
        print(f"  [ok] API docs : {api_url}")
        print(f"  [ok] Dashboard: {ui_url}")
        print("\n  Press Ctrl+C to stop both services.\n")

        if open_browser:
            time.sleep(3)
            try:
                webbrowser.open(ui_url)
            except Exception:  # pragma: no cover
                pass

        while True:
            for process in processes:
                code = process.poll()
                if code is not None:
                    print(f"  ! A service exited with code {code}; shutting down.")
                    return code or 1
            time.sleep(1.5)
    except KeyboardInterrupt:
        print("\n  Stopping...")
        return 0
    finally:
        _shutdown(processes)


def main() -> int:
    parser = argparse.ArgumentParser(description="Support Ticket Intelligence launcher")
    parser.add_argument(
        "command",
        nargs="?",
        default="all",
        choices=["all", "api", "ui", "ingest"],
        help="what to start (default: all)",
    )
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    args = parser.parse_args()

    if args.command == "ingest":
        return command_ingest()
    if args.command == "api":
        return command_api()
    if args.command == "ui":
        return command_ui()
    return command_all(open_browser=not args.no_browser)


if __name__ == "__main__":
    sys.exit(main())
