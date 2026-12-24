"""The desktop launcher must not shadow the `server` module.

Regression test for `UnboundLocalError: cannot access local variable 'server'`:
main() both imported the module and rebound the name to a uvicorn.Server, so
any earlier `server.<attr>` use inside main() failed. Under pythonw that
failure is silent, which is exactly what "run_desktop.bat does nothing" looked
like.
"""

import ast
from pathlib import Path
import subprocess
import sys

import pytest


SRC = Path(__file__).resolve().parents[1] / "desktop.py"


def test_launcher_can_open_before_server_imports():
    result = subprocess.run(
        [sys.executable, "-c",
         "import sys, desktop; print(sorted({'server', 'uvicorn'} & sys.modules.keys()))"],
        cwd=SRC.parent, capture_output=True, text=True, check=True,
    )
    assert result.stdout.strip() == "[]"


def test_pythonw_can_start_server_without_console(monkeypatch):
    import desktop
    import webview
    from unittest.mock import Mock

    monkeypatch.setenv("LRC_SYNC_NO_WARMUP", "1")
    window = Mock()
    monkeypatch.setattr(webview, "create_window", lambda *a, **kw: window)
    monkeypatch.setattr(webview, "start", lambda connect: connect())
    with monkeypatch.context() as m:
        m.setattr(sys, "stdout", None)
        m.setattr(sys, "stderr", None)
        thread = desktop._run_window("127.0.0.1", 0)
        thread.join(timeout=5)
    window.load_url.assert_called_once()
    assert window.load_url.call_args.args[0].startswith("http://127.0.0.1:")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop launcher")
def test_second_launcher_exits_and_releases_on_close():
    import desktop
    import uuid

    name = "LrcSyncTest-" + uuid.uuid4().hex
    with desktop._single_instance(name) as first:
        assert first
        with desktop._single_instance(name) as second:
            assert not second
    with desktop._single_instance(name) as reopened:
        assert reopened


@pytest.mark.skipif(sys.platform != "win32", reason="Windows startup notice")
def test_startup_notice_closes_when_window_appears():
    import ctypes
    import desktop
    import uuid

    title = uuid.uuid4().hex
    with desktop._startup_notice(title) as dismiss:
        assert ctypes.windll.user32.FindWindowW("Static", title)
        dismiss()
    assert not ctypes.windll.user32.FindWindowW("Static", title)


def test_main_does_not_rebind_the_server_module():
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    main = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    rebound = []
    for node in ast.walk(main):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "server":
                rebound.append(target.lineno)
    assert not rebound, (
        "main() assigns to 'server', which also names the imported module; "
        f"lines {rebound}. Use a distinct local name."
    )


def test_startup_failure_writes_a_log(tmp_path, monkeypatch):
    import desktop

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(desktop, "main", lambda: 1 / 0)

    with pytest.raises(ZeroDivisionError):
        try:
            desktop.main()
        except BaseException:
            desktop._report_startup_failure()
            raise

    log = tmp_path / "lrc-sync" / "desktop-error.log"
    assert log.exists()
    assert "ZeroDivisionError" in log.read_text(encoding="utf-8")
