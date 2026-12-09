"""Logging configuration helpers."""

import logging
import warnings


def configure_logging() -> None:
    """Configure application-wide logging and suppress known warnings."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    # Suppress noisy / irrelevant warnings
    warnings.filterwarnings("ignore", message=".*langchain-community.*is being sunset.*")
    warnings.filterwarnings("ignore", category=DeprecationWarning, module="langchain_community")

    # Reduce chatter from HTTP libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("pinecone").setLevel(logging.WARNING)
