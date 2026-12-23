"""The desktop launcher must not shadow the `server` module.

Regression test for `UnboundLocalError: cannot access local variable 'server'`:
main() both imported the module and rebound the name to a uvicorn.Server, so
any earlier `server.<attr>` use inside main() failed. Under pythonw that
failure is silent, which is exactly what "run_desktop.bat does nothing" looked
like.
"""

import ast
from pathlib import Path

import pytest


SRC = Path(__file__).resolve().parents[1] / "desktop.py"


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
