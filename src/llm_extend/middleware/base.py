from abc import ABC, abstractmethod
from llm_extend.core import Context


class Middleware(ABC):
    name: str = "base"

    def __init__(self, config: dict):
        self.config = config.get("middleware", {}).get(self.name, {})

    @abstractmethod
    def process(self, ctx: Context) -> Context:
        pass

    def should_run(self, ctx: Context) -> bool:
        # runs if explicitly flagged OR if auto_detect triggers
        if self.name in ctx.flags:
            return True
        if self.config.get("auto_detect", False):
            return self.detect(ctx)
        return False

    def detect(self, ctx: Context) -> bool:
        """Override for auto-detection logic"""
        return False
