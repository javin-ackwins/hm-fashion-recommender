"""Remember answers in Redis, so the same question is not worked out twice."""

import logging
from collections.abc import Callable
from typing import TypeVar

import redis
from pydantic import BaseModel

log = logging.getLogger("uvicorn.error")
T = TypeVar("T", bound=BaseModel)


class Cache:
    """Redis is a helper, never a requirement: if it is missing or down, we just do the work."""

    def __init__(self, url: str | None, seconds: int = 3600):
        self.seconds = seconds
        self.redis = redis.Redis.from_url(
            url, decode_responses=True, socket_timeout=0.2, socket_connect_timeout=0.2) if url else None

    def get_or_make(self, key: str, kind: type[T], make: Callable[[], T],
                    keep: Callable[[T], bool] = lambda answer: True) -> tuple[T, str]:
        """Return (answer, "hit") if we have it, otherwise make it, save it, and return "miss"."""
        try:
            saved = self.redis.get(key) if self.redis is not None else None
        except redis.RedisError as problem:
            log.warning("Redis not available: %r", problem)
            return make(), "off"
        if saved:
            return kind.model_validate_json(saved), "hit"
        answer = make()
        if self.redis is None:
            return answer, "off"
        if keep(answer):
            try:
                self.redis.set(key, answer.model_dump_json(), ex=self.seconds)
            except redis.RedisError as problem:
                log.warning("Redis not available: %r", problem)
        return answer, "miss"