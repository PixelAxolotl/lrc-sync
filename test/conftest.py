import pytest


@pytest.fixture(autouse=True)
def _fresh_state():
    """Starlette's TestClient calls itself "testserver"; forget loaded models."""
    import aligner
    import server
    from backends import stablets_backend
    server.ALLOWED_HOSTS.add("testserver")
    yield
    aligner._MODEL_CACHE.clear()
    stablets_backend._loaded = (None, None)
