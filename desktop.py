"""Launch lrc-sync in a single native desktop window."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import sys
import threading


@contextmanager
def _single_instance(name):
    if sys.platform != "win32" or not name:
        yield True
        return

    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateMutexW(None, False, name)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield ctypes.get_last_error() != 183  # ERROR_ALREADY_EXISTS
    finally:
        kernel.CloseHandle(handle)


def _focus_existing():
    import ctypes
    from ctypes import wintypes

    user = ctypes.windll.user32
    user.FindWindowW.restype = wintypes.HWND
    hwnd = wintypes.HWND(user.FindWindowW(None, "LRC Sync"))
    if hwnd:
        if user.IsIconic(hwnd):
            user.ShowWindowAsync(hwnd, 9)  # SW_RESTORE
        user.SetForegroundWindow(hwnd)


@contextmanager
def _startup_notice(title):
    import ctypes
    from ctypes import wintypes
    from concurrent.futures import Future

    user = ctypes.windll.user32
    user.CreateWindowExW.restype = wintypes.HWND
    created = Future()
    WM_CLOSE = 0x10

    def show():
        # Use Windows' built-in text control before importing the webview runtime.
        x = (user.GetSystemMetrics(0) - 280) // 2
        y = (user.GetSystemMetrics(1) - 70) // 2
        hwnd = None
        try:
            # Tool window, visible bordered popup, text centered on both axes.
            hwnd = wintypes.HWND(user.CreateWindowExW(
                0x80, "Static", title, 0x90800201, x, y, 280, 70, None, None, None, None,
            ))
        finally:
            created.set_result(hwnd)
        if hwnd:
            msg = wintypes.MSG()
            while user.GetMessageW(ctypes.byref(msg), hwnd, 0, 0) > 0:
                if msg.message == WM_CLOSE:
                    break
                user.DispatchMessageW(ctypes.byref(msg))
            user.DestroyWindow(hwnd)

    thread = threading.Thread(target=show, daemon=True)
    thread.start()

    def dismiss():
        hwnd = created.result()
        if hwnd and thread.is_alive():
            user.PostMessageW(hwnd, WM_CLOSE, 0, 0)
            thread.join(timeout=1)

    try:
        created.result()
        yield dismiss
    finally:
        dismiss()


class DesktopApi:
    """Native operations exposed to the web UI."""

    def save_file(self, filename: str, content: str) -> bool:
        """Show a native Save As dialog and write the generated text file."""
        import webview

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

    default = args.host == "127.0.0.1" and args.port == 0
    with _single_instance(r"Local\LrcSync.Desktop" if default else None) as first:
        if not first:
            _focus_existing()
            return
        if sys.platform == "win32" and sys.stdout is None:
            with _startup_notice("Starting LRC Sync…") as dismiss:
                thread = _run_window(args.host, args.port, dismiss)
        else:
            thread = _run_window(args.host, args.port)
    if thread is not None:
        thread.join(timeout=5)


def _run_window(host, port, on_shown=None):
    from concurrent.futures import Future
    import webview

    ready = Future()
    closed = threading.Event()
    failure = None
    uvicorn_server = None

    def serve():
        nonlocal uvicorn_server
        try:
            import uvicorn
            import server

            class LocalServer(uvicorn.Server):
                async def startup(self, sockets=None):
                    await super().startup(sockets)
                    if self.started and not closed.is_set():
                        bound_port = self.servers[0].sockets[0].getsockname()[1]
                        ready.set_result(f"http://{host}:{bound_port}")
                        server.start_model_warmup()

            server.CHARACTER_LEVEL = True
            server.ALLOWED_HOSTS.add(host.lower())
            # Uvicorn's console formatter calls isatty() on streams pythonw lacks.
            options = {"log_config": None} if sys.stdout is None or sys.stderr is None else {}
            uvicorn_server = LocalServer(uvicorn.Config(server.app, host=host, port=port, **options))
            if not closed.is_set():
                uvicorn_server.run()
        except BaseException as exc:
            if not ready.done():
                ready.set_exception(exc)
        finally:
            if not ready.done():
                ready.set_exception(RuntimeError("Unable to start the lrc-sync server"))

    def connect():
        nonlocal failure
        try:
            url = ready.result(timeout=30)
            if not closed.is_set():
                window.load_url(url)
        except BaseException as exc:
            if not closed.is_set():
                failure = exc.__context__ if isinstance(exc, SystemExit) and exc.__context__ else exc
                window.destroy()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    window = webview.create_window(
        "LRC Sync", width=960, height=800, js_api=DesktopApi(),
        background_color="#1a1a2e",
        html='<body style="background:#1a1a2e;color:#eee;display:grid;place-items:center;'
             'font:18px system-ui" role="status">Starting LRC Sync…</body>',
    )
    if on_shown:
        window.events.shown += on_shown
    try:
        webview.start(connect)
    finally:
        closed.set()
        ready.cancel()
        if uvicorn_server is not None:
            uvicorn_server.should_exit = True
    if failure is not None:
        detail = str(failure) or type(failure).__name__
        raise RuntimeError(f"Unable to start the lrc-sync server at {host}:{port}: {detail}") from failure
    return thread if uvicorn_server is not None else None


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
