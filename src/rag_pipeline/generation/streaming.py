from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncGenerator, Dict, List, Optional


class StreamEvent(str, Enum):
    START = "start"
    TOKEN = "token"
    END = "end"
    ERROR = "error"
    METADATA = "metadata"


@dataclass
class StreamingHandler:
    buffer: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    async def stream_response(
        self,
        content_generator: AsyncGenerator[str, None],
    ) -> AsyncGenerator[str, None]:
        yield self._format_event(StreamEvent.START, {"type": "stream_start"})

        async for token in content_generator:
            self.buffer.append(token)
            yield self._format_event(StreamEvent.TOKEN, {"token": token})

        yield self._format_event(
            StreamEvent.END,
            {
                "full_content": "".join(self.buffer),
                "metadata": self.metadata,
            },
        )

    def _format_event(self, event: StreamEvent, data: Dict[str, Any]) -> str:
        payload = json.dumps({"event": event.value, "data": data})
        return f"data: {payload}\n\n"

    def get_full_content(self) -> str:
        return "".join(self.buffer)

    def reset(self) -> None:
        self.buffer = []
        self.metadata = {}
