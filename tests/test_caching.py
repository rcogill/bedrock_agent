"""Tests for model-family-specific prompt caching behavior."""

from unittest.mock import MagicMock, patch

from langchain_aws.chat_models.bedrock_converse import _messages_to_bedrock
from langchain_core.messages import AIMessage

from bedrock_agent.agent import BedrockAgent
from bedrock_agent.caching import (
    CacheStrategy,
    resolve_cache_strategy,
    total_input_tokens,
    uses_message_checkpoints,
)
from bedrock_agent.config import AgentConfig


CLAUDE_MODEL = "us.anthropic.claude-opus-4-6-v1"
ERGO_MODEL = "global.amazon.ergo-1.0"


def make_config(model_id: str, **kwargs) -> AgentConfig:
    values = {
        "model": {"model_id": model_id, "max_tokens": 4096},
        "system_prompt": "You are a helpful assistant.",
        "tools": ["read_file"],
        "cache_enabled": True,
        "cache_tokens": 30000,
    }
    values.update(kwargs)
    return AgentConfig(**values)


class FakeLLM:
    """Captures bound tools and returns a plain-text response."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.bound_tools = None
        self.invocations = []

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self

    def invoke(self, messages):
        self.invocations.append(messages)
        return AIMessage(
            content="Done",
            usage_metadata={
                "input_tokens": 10,
                "output_tokens": 1,
                "total_tokens": 11,
            },
        )


def make_agent(config: AgentConfig) -> BedrockAgent:
    with (
        patch("bedrock_agent.agent.boto3.client", return_value=MagicMock()),
        patch("bedrock_agent.agent.ChatBedrockConverse", FakeLLM),
    ):
        return BedrockAgent(config)


class TestCacheStrategyResolution:
    def test_claude_uses_message_checkpoints(self):
        config = make_config(CLAUDE_MODEL)
        assert resolve_cache_strategy(config) is CacheStrategy.MESSAGE_CHECKPOINTS
        assert uses_message_checkpoints(resolve_cache_strategy(config))

    def test_ergo_uses_system_and_tool_checkpoints(self):
        config = make_config(ERGO_MODEL)
        assert resolve_cache_strategy(config) is CacheStrategy.SYSTEM_AND_TOOLS
        assert not uses_message_checkpoints(resolve_cache_strategy(config))

    def test_disabled_cache_uses_no_strategy(self):
        config = make_config(ERGO_MODEL, cache_enabled=False)
        assert resolve_cache_strategy(config) is CacheStrategy.NONE

    def test_unknown_family_is_not_sent_cache_controls(self):
        config = make_config("zai.glm-4.7-flash")
        assert resolve_cache_strategy(config) is CacheStrategy.NONE


class TestRequestConstruction:
    def test_claude_system_prompt_is_plain_text(self):
        agent = make_agent(make_config(CLAUDE_MODEL))
        system = agent._build_messages()[0]
        assert system.content == "You are a helpful assistant."

    def test_ergo_system_prompt_has_cache_checkpoint(self):
        agent = make_agent(make_config(ERGO_MODEL))
        system = agent._build_messages()[0]
        assert system.content == [
            {"type": "text", "text": "You are a helpful assistant."},
            {"cachePoint": {"type": "default"}},
        ]

    def test_ergo_tool_checkpoint_is_bound_but_not_executable(self):
        agent = make_agent(make_config(ERGO_MODEL))
        assert agent.llm_with_tools.bound_tools[-1] == {
            "cachePoint": {"type": "default"}
        }
        assert "read_file" in agent.tool_lookup
        assert len(agent.tools) == 1

    def test_claude_tools_do_not_get_ergo_checkpoint(self):
        agent = make_agent(make_config(CLAUDE_MODEL))
        assert agent.llm_with_tools.bound_tools == agent.tools

    def test_claude_user_message_has_cache_checkpoint(self):
        agent = make_agent(make_config(CLAUDE_MODEL))
        agent.chat("Hello")
        assert agent.conversation_history[0].content == [
            {"type": "text", "text": "Hello"},
            {"cachePoint": {"type": "default"}},
        ]

    def test_ergo_user_message_has_no_cache_checkpoint(self):
        agent = make_agent(make_config(ERGO_MODEL))
        agent.chat("Hello")
        assert agent.conversation_history[0].content == "Hello"

    def test_ergo_request_places_checkpoints_only_in_system_and_tools(self):
        agent = make_agent(make_config(ERGO_MODEL))
        agent.chat("Hello")
        messages = agent.llm_with_tools.invocations[0]

        bedrock_messages, system = _messages_to_bedrock(messages)

        assert system == [
            {"text": "You are a helpful assistant."},
            {"cachePoint": {"type": "default"}},
        ]
        assert bedrock_messages == [
            {"role": "user", "content": [{"text": "Hello"}]}
        ]


class TestUsageAccounting:
    def test_total_input_tokens_includes_cache_counters(self):
        usage = {
            "input_tokens": 100,
            "output_tokens": 10,
            "total_tokens": 110,
            "input_token_details": {
                "cache_read": 2000,
                "cache_creation": 3000,
            },
        }
        assert total_input_tokens(usage) == 5100

    def test_total_input_tokens_handles_absent_cache_details(self):
        assert total_input_tokens({"input_tokens": 42}) == 42
        assert total_input_tokens(None) == 0