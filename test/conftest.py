import pytest


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch, tmp_path_factory):
    """Starlette's TestClient calls itself "testserver"; forget loaded models.

    The transcript cache gets its own folder, or one test's words would be
    reused by the next and saved in the real cache.
    """
    monkeypatch.setenv("LRC_SYNC_CACHE_DIR", str(tmp_path_factory.mktemp("cache")))
    import aligner
    import server
    from backends import stablets_backend
    server.ALLOWED_HOSTS.add("testserver")
    yield
    aligner._MODEL_CACHE.clear()
    stablets_backend._MODEL_CACHE.clear()
