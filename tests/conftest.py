import pytest

from warehouse_agent.config import Settings
from warehouse_agent.data.generate import generate
from warehouse_agent.retrieval.embed import HashingEmbedder


@pytest.fixture(scope="session")
def db_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("wh") / "warehouse.duckdb"
    generate(path, seed=7, n_orders=12_000)
    return path


@pytest.fixture(scope="session")
def embedder():
    return HashingEmbedder()


@pytest.fixture()
def settings(db_path, tmp_path):
    s = Settings()
    s.db_path, s.cache_path, s.traces_path = db_path, tmp_path / "c.sqlite", tmp_path / "t.sqlite"
    s.vector_backend = "auto"
    return s
