# Desktop performance implementation plan

**Goal:** Make `run_desktop.bat` give prompt feedback and keep one window on repeated launches.

**Architecture:** Open the existing webview and prepare the local server concurrently. Keep model warmup asynchronous. Reduce repeated work in the editor and measure matching separately.

**Tech stack:** Python, pywebview, Windows, Uvicorn, JavaScript.

**Spec:** Approved desktop speed proposal in this conversation. Prefer the real window over a separate splash; a splash alone would leave all the startup work in sequence.

## Global constraints

Keep native saves, startup errors, custom ports and alignment quality. No new dependencies or model downloads.

## Review focus

Rapid relaunch, minimized window, close during startup, port conflict, validation immediately before publishing.

### Task 1: Desktop

- [x] Measure shown and ready events; test that `desktop.py` can start without importing the server and that duplicate launches exit.
- [x] Start the server beside the window, navigate on readiness, handle shutdown and errors. Use a Windows session guard for default launches.
- [x] Run `python -m pytest test/test_desktop_launch.py -q` and time the real window again.

### Task 2: Runtime

- [x] Exercise repeated progress and editor input in `static/app.js`; coalesce redundant updates while preserving synchronous validation.
- [x] Profile synthetic matching and optimize only proven redundant work with equivalent output.
- [x] Run `python -m pytest -q`, check the diff and review.
