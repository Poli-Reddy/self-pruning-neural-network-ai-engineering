"""
Cache abstraction — Redis with automatic in-memory fallback.

The calling code always imports this module and calls get/set/delete.
Whether Redis is reachable or not is transparent to the caller.

Rules:
  - Try Redis first at every operation.
  - On any RedisError, silently fall back to the in-memory dict.
  - TTL is honoured in both backends (in-memory via expiry timestamps).
"""

import json
import logging
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)

_redis_client: Optional[Any] = None
_mem_store: dict[str, tuple[Any, float]] = {}  # key -> (value, expiry_ts)


def init_redis(redis_url: str) -> None:
    """Attempt to connect to Redis.  Failure is non-fatal."""
    global _redis_client
    try:
        import redis
        client = redis.from_url(redis_url, socket_connect_timeout=2, decode_responses=True)
        client.ping()
        _redis_client = client
        logger.info("Redis connected at %s.", redis_url)
    except Exception as exc:
        logger.warning("Redis unavailable (%s) — using in-memory cache.", exc)
        _redis_client = None


def cache_set(key: str, value: Any, ttl: int = 300) -> None:
    """Store *value* (JSON-serialised) under *key* with TTL in seconds."""
    serialised = json.dumps(value)
    if _redis_client is not None:
        try:
            _redis_client.setex(key, ttl, serialised)
            return
        except Exception:
            logger.warning("Redis set failed for key '%s'; falling back.", key)
    # In-memory fallback
    _mem_store[key] = (value, time.time() + ttl)


def cache_get(key: str) -> Optional[Any]:
    """Retrieve and deserialise a cached value.  Returns None on miss or expiry."""
    if _redis_client is not None:
        try:
            raw = _redis_client.get(key)
            return json.loads(raw) if raw is not None else None
        except Exception:
            logger.warning("Redis get failed for key '%s'; falling back.", key)
    # In-memory fallback
    entry = _mem_store.get(key)
    if entry is None:
        return None
    value, expiry = entry
    if time.time() > expiry:
        _mem_store.pop(key, None)
        return None
    return value


def cache_delete(key: str) -> None:
    """Delete a cache entry from both Redis and the in-memory store."""
    if _redis_client is not None:
        try:
            _redis_client.delete(key)
        except Exception:
            logger.warning("Redis delete failed for key '%s'.", key)
    _mem_store.pop(key, None)
