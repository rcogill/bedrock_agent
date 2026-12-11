"""Model-family-specific prompt caching strategies for Bedrock Converse.

The agent configuration exposes two model-agnostic settings:

``cache_enabled``
    Whether explicit prompt caching should be used.
``cache_tokens``
    How often to move a message-level cache checkpoint. This applies only to
    model families that support checkpoints in the ``messages`` section.

Different Bedrock model families accept cache checkpoints in different parts
of a Converse request. Keep those differences here rather than scattering
model-name checks throughout the agent loop.
"""

from enum import Enum
from typing import Any

from langchain_core.messages import SystemMessage

from .config import AgentConfig


class CacheStrategy(str, Enum):
    """Prompt caching behavior supported by a model family."""

    NONE = "none"
    MESSAGE_CHECKPOINTS = "message_checkpoints"
    SYSTEM_AND_TOOLS = "system_and_tools"


def _base_model_id(model_id: str) -> str:
    """Return a lower-case model ID without an inference-profile prefix."""
    model_id = model_id.lower()
    for prefix in (
        "global.",
        "us.",
        "us-gov.",
        "eu.",
        "apac.",
        "amer.",
        "sa.",
        "jp.",
        "au.",
    ):
        if model_id.startswith(prefix):
            return model_id[len(prefix):]
    return model_id


def resolve_cache_strategy(config: AgentConfig) -> CacheStrategy:
    """Resolve the explicit caching strategy for the configured model.

    Claude models use checkpoints in the message history. Ergo accepts
    checkpoints only in the system prompt and tool definitions. Unknown model
    families are left uncached so that enabling caching cannot accidentally
    send unsupported cache blocks.
    """
    if not config.cache_enabled:
        return CacheStrategy.NONE

    model_id = _base_model_id(config.model.model_id)
    if model_id.startswith("anthropic.claude"):
        return CacheStrategy.MESSAGE_CHECKPOINTS
    if model_id.startswith("amazon.ergo"):
        return CacheStrategy.SYSTEM_AND_TOOLS
    return CacheStrategy.NONE


def cache_checkpoint() -> dict[str, Any]:
    """Build a Converse API cache checkpoint block."""
    return {"cachePoint": {"type": "default"}}


def build_system_message(
    system_prompt: str,
    strategy: CacheStrategy,
) -> SystemMessage:
    """Build the system message appropriate for the caching strategy."""
    if strategy is CacheStrategy.SYSTEM_AND_TOOLS:
        return SystemMessage(
            content=[
                {"type": "text", "text": system_prompt},
                cache_checkpoint(),
            ]
        )
    return SystemMessage(content=system_prompt)


def uses_message_checkpoints(strategy: CacheStrategy) -> bool:
    """Return whether ``cache_tokens`` applies to this strategy."""
    return strategy is CacheStrategy.MESSAGE_CHECKPOINTS


def total_input_tokens(usage_metadata: dict[str, Any] | None) -> int:
    """Return total prompt tokens, including Converse cache reads/writes.

    LangChain exposes Bedrock's cache counters under ``input_token_details``.
    Bedrock's ``inputTokens`` value excludes cache reads and writes when
    prompt caching is enabled, so all three counters are needed to measure
    the full prompt size.
    """
    if not usage_metadata:
        return 0

    details = usage_metadata.get("input_token_details") or {}
    return (
        usage_metadata.get("input_tokens", 0)
        + details.get("cache_read", 0)
        + details.get("cache_creation", 0)
    )