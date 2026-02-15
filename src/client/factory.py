"""
Factory for creating configured Cohere ClientV2 instances.

Centralises client creation so that API key resolution, base URL overrides,
and timeout configuration happen in one place.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import cohere

logger = logging.getLogger(__name__)


def create_client(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: Optional[float] = None,
) -> cohere.ClientV2:
    """Create and return a configured Cohere V2 client.

    Args:
        api_key: Cohere API key.  Falls back to the ``CO_API_KEY`` or
            ``COHERE_API_KEY`` environment variables if not provided.
        base_url: Override the default Cohere API base URL.
        timeout: Request timeout in seconds.

    Returns:
        A ready-to-use ``cohere.ClientV2`` instance.

    Raises:
        ValueError: If no API key can be resolved.
    """
    resolved_key = api_key or os.getenv("CO_API_KEY") or os.getenv("COHERE_API_KEY")
    if not resolved_key:
        raise ValueError(
            "A Cohere API key is required. Pass it directly, or set the "
            "CO_API_KEY or COHERE_API_KEY environment variable."
        )

    kwargs: dict = {"api_key": resolved_key}
    if base_url:
        kwargs["base_url"] = base_url
    if timeout is not None:
        kwargs["timeout"] = timeout

    client = cohere.ClientV2(**kwargs)
    logger.info("Cohere ClientV2 initialised (base_url=%s)", base_url or "default")
    return client
