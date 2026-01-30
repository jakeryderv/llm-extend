from dataclasses import dataclass, field
from pathlib import Path
import tomllib


@dataclass
class Context:
    raw_input: str
    prompt: str = ""
    history: list[dict] = field(default_factory=list)
    flags: set[str] = field(default_factory=set)
    config: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.prompt:
            self.prompt = self.raw_input


class Pipeline:
    def __init__(self, config: dict):
        self.config = config
        self._middleware: list = []

    def register(self, mw):
        self._middleware.append(mw)
        return self

    def run(self, ctx: Context) -> Context:
        for mw in self._middleware:
            if mw.should_run(ctx):
                ctx = mw.process(ctx)
        return ctx


def load_config(path: Path | None = None) -> dict:
    locations = [
        path,
        Path.cwd() / "config.toml",
        Path.home() / ".config" / "llm-extend" / "config.toml",
    ]
    for loc in locations:
        if loc and loc.exists():
            return tomllib.loads(loc.read_text())

    # fallback defaults
    return {
        "storage": {"embed_model": "sentence-transformers/all-MiniLM-L6-v2"},
        "middleware": {
            "history": {"auto_detect": True, "recency": 3, "retrieval_k": 5}
        },
        "llm": {},
    }
