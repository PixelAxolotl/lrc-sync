"""Line-level mode: a job can opt out of the character-level payloads.

The web UI sends ``character_level=false`` when the toggle is off; the server
must then skip the word/character stores and answer 404 on their endpoints
while still returning the LRC.
"""

import io
import time

import server
from aligner import AlignmentResult


def _fake_align(**kwargs):
    return AlignmentResult(
        lrc_text="[00:01.00]one\n[00:02.00]two\n",
        sync_text='{"lines":[]}',
        duration=4.0,
        words=[],
        lines=[],
    )


def _run_job(monkeypatch, **form):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(server, "align", _fake_align)
    client = TestClient(server.app)
    resp = client.post(
        "/api/jobs",
        data={"lyrics": "one\ntwo", "model": "tiny", "language": "en", **form},
        files={"audio": ("Song.mp3", io.BytesIO(b"fake audio"), "audio/mpeg")},
    )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["job_id"]

    deadline = time.time() + 10
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job.get("done"):
            return client, job_id, job
        time.sleep(0.05)
    raise AssertionError("job never finished")


def test_line_level_job_reports_flag_and_keeps_lrc(monkeypatch):
    client, job_id, job = _run_job(monkeypatch, character_level="false")
    assert job["character_level"] is False
    assert job["lrc"].startswith("[00:01.00]one")
    # No word/character payloads were built for this job.
    assert client.get(f"/api/jobs/{job_id}/words").status_code == 404
    assert client.get(f"/api/jobs/{job_id}/sync").status_code == 404


def test_character_level_job_keeps_payloads(monkeypatch):
    client, job_id, job = _run_job(monkeypatch, character_level="true")
    assert job["character_level"] is True
    assert client.get(f"/api/jobs/{job_id}/words").status_code == 200
    assert client.get(f"/api/jobs/{job_id}/sync").status_code == 200


def test_omitted_flag_falls_back_to_server_default(monkeypatch):
    monkeypatch.setattr(server, "CHARACTER_LEVEL", False)
    client, job_id, job = _run_job(monkeypatch)
    assert job["character_level"] is False
    assert client.get(f"/api/jobs/{job_id}/sync").status_code == 404
