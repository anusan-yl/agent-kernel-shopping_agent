"""Tests for Strands tool binding and execution."""

from typing import Any

import pytest
from strands import Agent
from strands.models.model import Model

from agentkernel.framework.strands.strands import StrandsToolBuilder


class NoInferenceModel(Model):
    """Local test model that does not allow LLM inference."""

    def __init__(self) -> None:
        self.config = {
            "model_id": "test-model",
            "context_window_limit": 8192,
        }

    def update_config(self, **model_config: Any) -> None:
        self.config.update(model_config)

    def get_config(self) -> dict[str, Any]:
        return self.config

    def structured_output(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Structured output is not expected")

    def stream(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("LLM inference is not expected")


def get_price(product: str) -> int:
    """Get the product price."""
    return 1000


def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


async def lookup(name: str) -> str:
    """Look up a name."""
    return f"Found: {name}"


class TestStrandsToolBuilder:

    def test_bind_empty_list(self) -> None:
        assert StrandsToolBuilder.bind([]) == []

    def test_bind_preserves_order(self) -> None:
        tools = StrandsToolBuilder.bind([get_price, add, lookup])

        assert isinstance(tools, list)
        assert len(tools) == 3
        assert [t.tool_name for t in tools] == [
            "get_price",
            "add",
            "lookup",
        ]

    def test_non_callable_is_rejected(self):
        with pytest.raises(TypeError, match="Expected a callable"):
            StrandsToolBuilder.bind(["invalid"])  # type: ignore[arg-type]

    def test_native_options_are_forwarded(self):
        [tool] = StrandsToolBuilder.bind(
            [get_price],
            name="product_price",
        )
        assert tool.tool_name == "product_price"

    def test_invalid_option_is_rejected(self):
        with pytest.raises(TypeError):
            StrandsToolBuilder.bind(
                [get_price],
                not_an_option=True,
            )

    def test_unsupported_approval_is_rejected(self):
        with pytest.raises(TypeError, match="approval"):
            StrandsToolBuilder.bind(
                [get_price],
                needs_approval=True,
            )


class TestStrandsToolExecution:

    def test_sync_tool_execution(self) -> None:
        tools = StrandsToolBuilder.bind([add])

        agent = Agent(
            model=NoInferenceModel(),
            tools=tools,
            callback_handler=None,
            background_tasks=False,
        )

        result = agent.tool.add(a=3, b=4)

        assert result["status"] == "success"
        assert result["content"][0]["text"] == "7"

    def test_async_tool_execution(self) -> None:
        tools = StrandsToolBuilder.bind([lookup])

        agent = Agent(
            model=NoInferenceModel(),
            tools=tools,
            callback_handler=None,
            background_tasks=False,
        )

        result = agent.tool.lookup(name="John")

        assert result["status"] == "success"
        assert result["content"][0]["text"] == "Found: John"
