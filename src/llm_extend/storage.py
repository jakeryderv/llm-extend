import sqlite3
import json
from pathlib import Path
import numpy as np
import llm


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


class Storage:
    def __init__(self, config: dict):
        self.config = config.get("storage", {})

        # use llm's db or custom path
        llm_db = Path.home() / ".config" / "io.datasette.llm" / "logs.db"
        self.db_path = Path(self.config.get("db_path", llm_db))

        self.embed_model = self.config.get(
            "embed_model", "sentence-transformers/all-MiniLM-L6-v2"
        )
        self._embedder = None

        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            # add embeddings table if not exists
            conn.execute("""
                CREATE TABLE IF NOT EXISTS llx_embeddings (
                    id INTEGER PRIMARY KEY,
                    response_id TEXT UNIQUE,
                    embedding BLOB
                )
            """)

    @property
    def embedder(self):
        if not self._embedder:
            self._embedder = llm.get_embedding_model(self.embed_model)
        return self._embedder

    def get_recent(self, k: int) -> list[dict]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT prompt, response, datetime_utc
                FROM responses
                ORDER BY datetime_utc DESC
                LIMIT ?
            """,
                (k,),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]  # chronological

    def search_similar(self, query: str, k: int) -> list[dict]:
        query_emb = np.array(self.embedder.embed(query))

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("""
                SELECT r.prompt, r.response, r.datetime_utc, e.embedding
                FROM responses r
                JOIN llx_embeddings e ON r.id = e.response_id
            """).fetchall()

        scored = []
        for row in rows:
            emb = np.frombuffer(row["embedding"], dtype=np.float32)
            score = cosine_sim(query_emb, emb)
            scored.append((score, dict(row)))

        scored.sort(reverse=True, key=lambda x: x[0])
        return [item for _, item in scored[:k]]

    def embed_missing(self):
        """Backfill embeddings for responses without them"""
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute("""
                SELECT id, prompt, response FROM responses
                WHERE id NOT IN (SELECT response_id FROM llx_embeddings)
            """).fetchall()

            for rid, prompt, response in rows:
                text = f"{prompt}\n{response}"
                emb = np.array(self.embedder.embed(text), dtype=np.float32)
                conn.execute(
                    "INSERT INTO llx_embeddings (response_id, embedding) VALUES (?, ?)",
                    (rid, emb.tobytes()),
                )
            conn.commit()
        return len(rows)
