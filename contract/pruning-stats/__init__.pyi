from typing import Protocol

class PruningStats(Protocol):
    """Read-only pruning statistics for the active AstrBot conversation."""

    async def preview(self, umo: str, cid: str, detail: bool = False) -> str:
        """Return a Chinese summary, or an empty string on a scope mismatch.

        Pass the event's unified origin and current conversation ID. Set detail
        for a multi-line breakdown. Never updates selection or returns content.
        """
