import sqlite3
import numpy as np
from llm_extend.storage import cosine_sim, Storage


class TestCosineSim:
    def test_identical_vectors(self):
        a = np.array([1.0, 0.0, 0.0])
        assert cosine_sim(a, a) > 0.99

    def test_orthogonal_vectors(self):
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        assert abs(cosine_sim(a, b)) < 0.01

    def test_opposite_vectors(self):
        a = np.array([1.0, 0.0])
        b = np.array([-1.0, 0.0])
        assert cosine_sim(a, b) < -0.99

    def test_zero_vector_does_not_crash(self):
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 0.0])
        # epsilon prevents division by zero
        result = cosine_sim(a, b)
        assert result == 0.0


class TestStorage:
    def test_init_creates_embeddings_table(self, tmp_path):
        db_path = tmp_path / "test.db"
        _create_responses_table(db_path)

        config = {"storage": {"db_path": str(db_path), "embed_model": "test"}}
        Storage(config)

        with sqlite3.connect(db_path) as conn:
            tables = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='llx_embeddings'"
            ).fetchall()
        assert len(tables) == 1

    def test_get_recent(self, tmp_path):
        db_path = tmp_path / "test.db"
        _create_responses_table(db_path)
        _insert_responses(db_path, [
            ("1", "first question", "first answer", "2024-01-01T00:00:00"),
            ("2", "second question", "second answer", "2024-01-02T00:00:00"),
            ("3", "third question", "third answer", "2024-01-03T00:00:00"),
        ])

        config = {"storage": {"db_path": str(db_path), "embed_model": "test"}}
        storage = Storage(config)
        results = storage.get_recent(2)

        assert len(results) == 2
        # should be chronological (oldest first)
        assert results[0]["prompt"] == "second question"
        assert results[1]["prompt"] == "third question"

    def test_get_recent_returns_empty_on_no_data(self, tmp_path):
        db_path = tmp_path / "test.db"
        _create_responses_table(db_path)

        config = {"storage": {"db_path": str(db_path), "embed_model": "test"}}
        storage = Storage(config)
        results = storage.get_recent(5)
        assert results == []


class TestStorageSearchAndEmbed:
    def test_search_similar_with_precomputed_embeddings(self, tmp_path):
        db_path = tmp_path / "test.db"
        _create_responses_table(db_path)
        _insert_responses(db_path, [
            ("1", "python basics", "python is a language", "2024-01-01T00:00:00"),
            ("2", "rust basics", "rust is a language", "2024-01-02T00:00:00"),
        ])

        config = {"storage": {"db_path": str(db_path), "embed_model": "test"}}
        storage = Storage(config)

        # manually insert embeddings
        emb1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        emb2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "INSERT INTO llx_embeddings (response_id, embedding) VALUES (?, ?)",
                ("1", emb1.tobytes()),
            )
            conn.execute(
                "INSERT INTO llx_embeddings (response_id, embedding) VALUES (?, ?)",
                ("2", emb2.tobytes()),
            )

        # mock the embedder to return a vector close to emb1
        storage._embedder = _FakeEmbedder([0.9, 0.1, 0.0])

        results = storage.search_similar("python", k=2)
        assert len(results) == 2
        # python should be first (most similar)
        assert results[0]["prompt"] == "python basics"

    def test_embed_missing(self, tmp_path):
        db_path = tmp_path / "test.db"
        _create_responses_table(db_path)
        _insert_responses(db_path, [
            ("1", "question one", "answer one", "2024-01-01T00:00:00"),
            ("2", "question two", "answer two", "2024-01-02T00:00:00"),
        ])

        config = {"storage": {"db_path": str(db_path), "embed_model": "test"}}
        storage = Storage(config)
        storage._embedder = _FakeEmbedder([1.0, 0.0, 0.0])

        count = storage.embed_missing()
        assert count == 2

        # running again should embed nothing
        count = storage.embed_missing()
        assert count == 0


# --- Helpers ---


def _create_responses_table(db_path):
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS responses (
                id TEXT PRIMARY KEY,
                prompt TEXT,
                response TEXT,
                datetime_utc TEXT
            )
        """)


def _insert_responses(db_path, rows):
    with sqlite3.connect(db_path) as conn:
        conn.executemany(
            "INSERT INTO responses (id, prompt, response, datetime_utc) VALUES (?, ?, ?, ?)",
            rows,
        )


class _FakeEmbedder:
    def __init__(self, default_vector):
        self._vec = default_vector

    def embed(self, text):
        return self._vec
