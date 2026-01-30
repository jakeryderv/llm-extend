import re
from llm_extend.middleware.base import Middleware
from llm_extend.core import Context
from llm_extend.storage import Storage

# patterns suggesting user wants context
CONTEXT_SIGNALS = [
    r"\b(earlier|before|previous|last time|we discussed|you said|you mentioned)\b",
    r"\b(remember|recall|go back|continue|as I said)\b",
    r"^(why|how come|what about)\??\s*$",  # short follow-ups
]


class HistoryMiddleware(Middleware):
    name = "history"

    def __init__(self, config: dict, storage: Storage):
        super().__init__(config)
        self.storage = storage
        self.recency_k = self.config.get("recency", 3)
        self.retrieval_k = self.config.get("retrieval_k", 5)

    def detect(self, ctx: Context) -> bool:
        text = ctx.raw_input.lower()
        return any(re.search(p, text, re.I) for p in CONTEXT_SIGNALS)

    def process(self, ctx: Context) -> Context:
        relevant = []

        # In session mode, conversation handles recency natively —
        # only inject semantic search results for older relevant context
        in_session = "session" in ctx.flags

        if not in_session and self.recency_k > 0:
            relevant.extend(self.storage.get_recent(self.recency_k))

        # semantic search for more
        if self.retrieval_k > 0:
            similar = self.storage.search_similar(ctx.raw_input, k=self.retrieval_k)
            # dedupe against recency
            seen = {(m["prompt"], m["response"]) for m in relevant}
            for m in similar:
                if (m["prompt"], m["response"]) not in seen:
                    relevant.append(m)

        ctx.history = relevant
        ctx.prompt = self._inject_history(ctx.raw_input, relevant)
        return ctx

    def _inject_history(self, query: str, history: list[dict]) -> str:
        if not history:
            return query

        history_block = "\n".join(
            f"User: {m['prompt']}\nAssistant: {m['response']}" for m in history
        )
        return f"""Relevant conversation history:
<history>
{history_block}
</history>

Current question: {query}"""
