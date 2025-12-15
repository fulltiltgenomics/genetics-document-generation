"""Disk caching utilities for API results."""

import hashlib
import json
from pathlib import Path
from typing import Any

import aiofiles

from .logging import get_logger

logger = get_logger()


class DiskCache:
    """Simple disk-based cache for API responses."""

    def __init__(self, cache_dir: Path, read_enabled: bool = True, write_enabled: bool = True):
        """Initialize cache.

        Args:
            cache_dir: Directory where cache files will be stored
            read_enabled: Whether reading from cache is enabled
            write_enabled: Whether writing to cache is enabled
        """
        self._cache_dir = cache_dir
        self._read_enabled = read_enabled
        self._write_enabled = write_enabled
        if read_enabled or write_enabled:
            cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_cache_key(self, endpoint: str, params: dict[str, Any]) -> str:
        """Generate cache key from endpoint and parameters.

        Args:
            endpoint: API endpoint or operation identifier
            params: Parameters for the operation

        Returns:
            Hash-based cache key
        """
        key_data = json.dumps({"endpoint": endpoint, "params": params}, sort_keys=True)
        return hashlib.sha256(key_data.encode()).hexdigest()

    def _get_cache_path(self, cache_key: str) -> Path:
        """Get file path for cache key.

        Args:
            cache_key: Cache key

        Returns:
            Path to cache file
        """
        # organize cache files into subdirectories based on first 2 chars of hash
        subdir = cache_key[:2]
        cache_subdir = self._cache_dir / subdir
        cache_subdir.mkdir(exist_ok=True)
        return cache_subdir / f"{cache_key}.json"

    async def get(self, endpoint: str, params: dict[str, Any]) -> Any | None:
        """Retrieve cached result.

        Args:
            endpoint: API endpoint or operation identifier
            params: Parameters for the operation

        Returns:
            Cached result if found, None otherwise
        """
        if not self._read_enabled:
            return None

        cache_key = self._get_cache_key(endpoint, params)
        cache_path = self._get_cache_path(cache_key)

        if not cache_path.exists():
            logger.debug(f"Cache miss: {endpoint} {params}")
            return None

        try:
            async with aiofiles.open(cache_path) as f:
                content = await f.read()
                result = json.loads(content)
                logger.debug(f"Cache hit: {endpoint} {params}")
                return result
        except Exception as e:
            logger.warning(f"Error reading cache file {cache_path}: {e}")
            return None

    async def set(self, endpoint: str, params: dict[str, Any], result: Any) -> None:
        """Store result in cache.

        Args:
            endpoint: API endpoint or operation identifier
            params: Parameters for the operation
            result: Result to cache
        """
        if not self._write_enabled:
            return

        cache_key = self._get_cache_key(endpoint, params)
        cache_path = self._get_cache_path(cache_key)

        try:
            async with aiofiles.open(cache_path, "w") as f:
                await f.write(json.dumps(result))
                logger.debug(f"Cached result: {endpoint} {params}")
        except Exception as e:
            logger.warning(f"Error writing cache file {cache_path}: {e}")
