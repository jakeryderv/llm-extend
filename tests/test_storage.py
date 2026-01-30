from unittest.mock import MagicMock
from llm_extend.storage import Storage
import sqlite_utils


def _make_storage(db):
    """Create a Storage instance backed by a given sqlite_utils.Database."""
    config = {"storage": {"db_path": ":memory:", "embed_model": "test"}}
    storage = Storage(config)
    storage._db = db
    return storage


def _make_db_with_responses(rows=None):
    """Create an in-memory DB with a responses table and optional rows."""
    db = sqlite_utils.Database(memory=True)
    db["responses"].insert_all(
        [
            {
                "id": r[0],
                "prompt": r[1],
                "response": r[2],
                "datetime_utc": r[3],
            }
            for r in (rows or [])
        ],
        pk="id",
    )
    return db


class TestGetRecent:
    def test_returns_recent_in_chronological_order(self):
        db = _make_db_with_responses(
            [
                ("1", "first question", "first answer", "2024-01-01T00:00:00"),
                ("2", "second question", "second answer", "2024-01-02T00:00:00"),
                ("3", "third question", "third answer", "2024-01-03T00:00:00"),
            ]
        )
        storage = _make_storage(db)
        results = storage.get_recent(2)
        assert len(results) == 2
        assert results[0]["prompt"] == "second question"
        assert results[1]["prompt"] == "third question"

    def test_returns_empty_on_no_data(self):
        db = _make_db_with_responses([])
        storage = _make_storage(db)
        results = storage.get_recent(5)
        assert results == []

    def test_returns_empty_when_no_responses_table(self):
        db = sqlite_utils.Database(memory=True)
        storage = _make_storage(db)
        results = storage.get_recent(5)
        assert results == []


class TestSearchSimilar:
    def test_returns_results_from_collection(self):
        db = sqlite_utils.Database(memory=True)
        storage = _make_storage(db)

        entry1 = MagicMock()
        entry1.metadata = {
            "prompt": "python basics",
            "response": "python is a language",
            "datetime_utc": "2024-01-01T00:00:00",
        }
        entry2 = MagicMock()
        entry2.metadata = {
            "prompt": "rust basics",
            "response": "rust is a language",
            "datetime_utc": "2024-01-02T00:00:00",
        }

        mock_collection = MagicMock()
        mock_collection.similar.return_value = [entry1, entry2]
        storage._collection = mock_collection

        results = storage.search_similar("python", k=2)
        assert len(results) == 2
        assert results[0]["prompt"] == "python basics"
        assert results[1]["prompt"] == "rust basics"
        mock_collection.similar.assert_called_once_with("python", number=2)

    def test_handles_missing_metadata(self):
        db = sqlite_utils.Database(memory=True)
        storage = _make_storage(db)

        entry = MagicMock()
        entry.metadata = None

        mock_collection = MagicMock()
        mock_collection.similar.return_value = [entry]
        storage._collection = mock_collection

        results = storage.search_similar("query", k=1)
        assert len(results) == 1
        assert results[0]["prompt"] == ""


class TestLogResponse:
    def test_logs_and_embeds_response(self):
        db = sqlite_utils.Database(memory=True)
        storage = _make_storage(db)

        mock_collection = MagicMock()
        storage._collection = mock_collection

        mock_response = MagicMock()
        mock_response.prompt.prompt = "hello"
        mock_response.text.return_value = "world"
        mock_response.id = "resp-1"
        mock_response.datetime_utc.return_value = "2024-01-01T00:00:00"

        storage.log_response(mock_response)

        mock_response.log_to_db.assert_called_once_with(db)
        mock_collection.embed.assert_called_once_with(
            "resp-1",
            "hello\nworld",
            metadata={
                "prompt": "hello",
                "response": "world",
                "datetime_utc": "2024-01-01T00:00:00",
            },
            store=True,
        )


class TestEmbedMissing:
    def test_embeds_responses_not_yet_embedded(self):
        db = _make_db_with_responses(
            [
                ("1", "question one", "answer one", "2024-01-01T00:00:00"),
                ("2", "question two", "answer two", "2024-01-02T00:00:00"),
            ]
        )
        storage = _make_storage(db)

        mock_collection = MagicMock()
        mock_collection.id = 1
        storage._collection = mock_collection

        count = storage.embed_missing()
        assert count == 2
        assert mock_collection.embed.call_count == 2

    def test_skips_already_embedded(self):
        db = _make_db_with_responses(
            [
                ("1", "question one", "answer one", "2024-01-01T00:00:00"),
                ("2", "question two", "answer two", "2024-01-02T00:00:00"),
            ]
        )
        # Create embeddings table with one already embedded
        db["embeddings"].insert({"id": "1", "collection_id": 1})

        storage = _make_storage(db)
        mock_collection = MagicMock()
        mock_collection.id = 1
        storage._collection = mock_collection

        count = storage.embed_missing()
        assert count == 1
        mock_collection.embed.assert_called_once()
        call_args = mock_collection.embed.call_args
        assert call_args[0][0] == "2"

    def test_returns_zero_when_no_responses_table(self):
        db = sqlite_utils.Database(memory=True)
        storage = _make_storage(db)
        assert storage.embed_missing() == 0
