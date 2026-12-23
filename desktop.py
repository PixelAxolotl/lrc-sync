"""Launch lrc-sync in a single native desktop window."""
import argparse
from pathlib import Path
import threading
import time

import uvicorn
import webview

import server

server.CHARACTER_LEVEL = True
app = server.app


class DesktopApi:
    """Native operations exposed to the web UI."""

    def save_file(self, filename: str, content: str) -> bool:
        """Show a native Save As dialog and write the generated text file."""
        filename = Path(filename or "output.txt").name
        suffix = Path(filename).suffix.lower()
        file_types = (
            "LRC files (*.lrc)",
            "JSON files (*.json)",
            "Text files (*.txt)",
            "All files (*.*)",
        )
        selected = webview.windows[0].create_file_dialog(
            webview.SAVE_DIALOG,
            save_filename=filename,
            file_types=file_types,
        )
        if not selected:
            return False
        path = selected[0] if isinstance(selected, (list, tuple)) else selected
        Path(path).write_text(content, encoding="utf-8", newline="")
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description="lrc-sync desktop application")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--port", type=int, default=0,
        help="Local port (0 selects an available port)",
    )
    args = parser.parse_args()

    server.ALLOWED_HOSTS.add(args.host.lower())
    server.start_model_warmup()

    config = uvicorn.Config(app, host=args.host, port=args.port, log_level="info")
    # Name this `uvicorn_server`, not `server`: `server` is the imported module,
    # and rebinding it inside main() made `server.start_model_warmup()` above a
    # local-variable lookup, which raised UnboundLocalError before the window
    # could open (invisible under pythonw).
    uvicorn_server = uvicorn.Server(config)
    thread = threading.Thread(target=uvicorn_server.run, daemon=True)
    thread.start()

    deadline = time.monotonic() + 30
    while (not uvicorn_server.started and not uvicorn_server.should_exit
           and time.monotonic() < deadline):
        time.sleep(0.1)
    if not uvicorn_server.started:
        uvicorn_server.should_exit = True
        thread.join(timeout=5)
        raise RuntimeError("Unable to start the lrc-sync server")

    port = uvicorn_server.servers[0].sockets[0].getsockname()[1]
    url = f"http://{args.host}:{port}"
    window = webview.create_window(
        "LRC Sync", url, width=960, height=800, js_api=DesktopApi()
    )

    def close_server() -> None:
        uvicorn_server.should_exit = True

    window.events.closed += close_server
    try:
        webview.start()
    finally:
        uvicorn_server.should_exit = True
        thread.join(timeout=5)


def _report_startup_failure() -> None:
    """Make a crash visible: pythonw has no console to print a traceback to."""
    import os
    import sys
    import traceback

    detail = traceback.format_exc()
    log_dir = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "lrc-sync"
    log_path = log_dir / "desktop-error.log"
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path.write_text(detail, encoding="utf-8")
    except OSError:
        log_path = None

    # pythonw sets sys.stdout to None. With a real console the traceback is
    # already visible, and a modal dialog would block automated runs.
    if os.name == "nt" and sys.stdout is None:
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(
                None,
                f"LRC Sync could not start.\n\n{detail.strip().splitlines()[-1]}\n\n"
                + (f"Full details: {log_path}" if log_path else ""),
                "LRC Sync",
                0x10,  # MB_ICONERROR
            )
        except Exception:
            pass


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        _report_startup_failure()
        raise
