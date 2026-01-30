from __future__ import annotations

from pathlib import Path

import llm
from llm.migrations import migrate
import sqlite_utils


class Storage:
    def __init__(self, config: dict):
        self.config = config.get("storage", {})

        llm_db = Path.home() / ".config" / "io.datasette.llm" / "logs.db"
        self.db_path = Path(self.config.get("db_path", llm_db))

        self.embed_model = self.config.get(
            "embed_model", "sentence-transformers/all-MiniLM-L6-v2"
        )

        self._db: sqlite_utils.Database | None = None
        self._collection: llm.Collection | None = None

    @property
    def db(self) -> sqlite_utils.Database:
        if self._db is None:
            self._db = sqlite_utils.Database(str(self.db_path))
            migrate(self._db)
        return self._db

    @property
    def collection(self) -> llm.Collection:
        if self._collection is None:
            self._collection = llm.Collection(
                "llx", db=self.db, model_id=self.embed_model
            )
        return self._collection

    def log_response(self, response: llm.Response):
        """Persist response to DB and embed it."""
        response.log_to_db(self.db)
        text = f"{response.prompt.prompt}\n{response.text()}"
        self.collection.embed(
            response.id,
            text,
            metadata={
                "prompt": response.prompt.prompt,
                "response": response.text(),
                "datetime_utc": response.datetime_utc(),
            },
            store=True,
        )

    def get_recent(self, k: int) -> list[dict]:
        if "responses" not in self.db.table_names():
            return []
        rows = list(
            self.db["responses"].rows_where(order_by="datetime_utc desc", limit=k)
        )
        results = []
        for row in reversed(rows):  # chronological
            results.append(
                {
                    "prompt": row.get("prompt", ""),
                    "response": row.get("response") or row.get("response_json") or "",
                    "datetime_utc": row.get("datetime_utc", ""),
                }
            )
        return results

    def search_similar(self, query: str, k: int) -> list[dict]:
        entries = self.collection.similar(query, number=k)
        results = []
        for entry in entries:
            meta = entry.metadata or {}
            results.append(
                {
                    "prompt": meta.get("prompt", ""),
                    "response": meta.get("response", ""),
                    "datetime_utc": meta.get("datetime_utc", ""),
                }
            )
        return results

    def embed_missing(self) -> int:
        if "responses" not in self.db.table_names():
            return 0

        # Find which response IDs are already embedded in our collection
        existing_ids = set()
        if "embeddings" in self.db.table_names():
            for row in self.db["embeddings"].rows_where(
                "collection_id = ?", [self.collection.id]
            ):
                existing_ids.add(row["id"])

        count = 0
        for row in self.db["responses"].rows:
            rid = str(row["id"])
            if rid in existing_ids:
                continue
            prompt = row.get("prompt", "")
            response = row.get("response") or row.get("response_json") or ""
            text = f"{prompt}\n{response}"
            self.collection.embed(
                rid,
                text,
                metadata={
                    "prompt": prompt,
                    "response": response,
                    "datetime_utc": row.get("datetime_utc", ""),
                },
                store=True,
            )
            count += 1
        return count
