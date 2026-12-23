import threading
import time

import pytest
from fastapi.testclient import TestClient

import aligner
import lrclib
import server

PUBLISH = dict(track="t", artist="a", duration="10", lrc="[00:01.00]x")


@pytest.fixture
def client():
    with TestClient(server.app) as c:  # one event loop for all requests
        yield c


def wait_done(client, job_id):
    for _ in range(200):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["done"]:
            return job
        time.sleep(0.02)
    pytest.fail("job never finished")


def start(client, **data):
    return client.post("/api/jobs", data={"lyrics": "x", "language": "en", **data},
                       files={"audio": ("a.mp3", b"x")})


def test_slow_publish_does_not_block_other_requests(client, monkeypatch):
    release, started = threading.Event(), threading.Event()

    def slow(**k):
        started.set()
        assert release.wait(5)
        return {"id": 1}
    monkeypatch.setattr(lrclib, "publish_lrc", slow)
    t = threading.Thread(target=lambda: client.post("/api/publish", data=PUBLISH))
    t.start()
    assert started.wait(5)
    begin = time.monotonic()
    assert client.get("/api/health").status_code == 200
    took = time.monotonic() - begin
    release.set()
    t.join()
    assert took < 2


@pytest.mark.parametrize("headers, status", [
    ({}, 200),
    ({"Origin": "http://testserver"}, 200),
    ({"Origin": "https://evil.example"}, 403),
    ({"Origin": "null"}, 403),
    ({"Host": "evil.example", "Origin": "http://evil.example"}, 403),
    ({"Host": "192.168.1.5:8000", "Origin": "http://192.168.1.5:8000"}, 200),
    ({"Host": "[::1]:8000"}, 200),
])
def test_other_websites_are_blocked(client, monkeypatch, headers, status):
    monkeypatch.setattr(lrclib, "publish_lrc", lambda **k: {"id": 1})
    assert client.post("/api/publish", data=PUBLISH, headers=headers).status_code == status


@pytest.mark.parametrize("bad", [
    {"model": "../../etc"}, {"method": "bogus"}, {"beam_size": "-4"},
    {"accept_threshold": "99"}, {"similarity": "x"}, {"url": "file:///etc/passwd"}])
def test_bad_settings_are_rejected_up_front(client, bad):
    r = start(client, **bad)
    assert r.status_code == 400 and r.json()["error"]


def test_jobs_run_one_at_a_time_and_a_waiting_job_can_be_cancelled(client, monkeypatch, tmp_path):
    release, running = threading.Event(), threading.Event()

    def backend(*a, **k):
        running.set()
        assert release.wait(10)
        return [aligner.WordTimestamp("x", 1, 2, 0.9)]
    monkeypatch.setattr(aligner, "get_backend", lambda m: backend)
    monkeypatch.setattr(aligner, "convert_to_wav", lambda p: str(tmp_path / "none.wav"))
    first = start(client).json()["job_id"]
    assert running.wait(5)
    second = start(client).json()["job_id"]
    client.post(f"/api/jobs/{second}/cancel")
    assert wait_done(client, second)["stage"] == "cancelled"
    release.set()
    job = wait_done(client, first)
    assert job["lrc"] == "[00:01.00]x\n"
    assert client.get(f"/api/jobs/{first}/words").json()["words"]


@pytest.mark.parametrize("method", aligner.METHODS)
def test_download_all_uses_the_chosen_method(client, monkeypatch, method):
    got = []
    monkeypatch.setattr(aligner, "download_model", lambda name, m: got.append((name, m)))
    assert client.post("/api/models/download-all", data={"method": method}).status_code == 200
    for _ in range(100):
        if client.get("/api/models/download-status").json()["done"]:
            break
        time.sleep(0.02)
    assert ("medium", method) in got and len(got) == 9
