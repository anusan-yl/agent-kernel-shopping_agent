"""Tests for StrandsToolBuilder."""

import pickle
from collections.abc import AsyncGenerator
from typing import Any
from unittest.mock import AsyncMock, Mock
import asyncio
import pytest

from strands import Agent
from strands.models.model import Model
from strands.types.content import ContentBlock


from agentkernel.core import Runtime, Session, ToolContext
from agentkernel.core.model import AgentReplyText, AgentRequestText, AgentRequest
from agentkernel.core.session.in_memory import InMemorySessionStore
from agentkernel.core.tool import SystemToolFactory
from agentkernel.framework.strands.strands import (
    StrandsAgent,
    StrandsAgentSpec,
    StrandsRunner,
    StrandsSession,
    StrandsToolBuilder,
)
from agentkernel.core.event import (
    MessageStart,
    MessageEnd,
    TextDelta,
)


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


class FakeResponseModel(NoInferenceModel):

    async def stream(self, *args: Any, **kwargs: Any) -> Any:

        yield {"messageStart": {"role": "assistant"}}

        yield {"contentBlockDelta": {"delta": {"text": "Hello John"}}}

        yield {"contentBlockStop": {}}

        yield {"messageStop": {"stopReason": "end_turn"}}

        yield {
            "metadata": {
                "usage": {
                    "inputTokens": 10,
                    "outputTokens": 2,
                    "totalTokens": 12,
                },
                "metrics": {"latencyMs": 1},
            }
        }


def get_price(product: str) -> int:
    """Get the product price."""
    return 1000


def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


async def lookup(name: str) -> str:
    """Look up a name."""
    return f"Found: {name}"


def greet(name: str, greeting: str = "Hello") -> str:
    """Greet a person."""
    return f"{greeting} {name}"


class TestStrandsToolBuilder:

    def test_bind_returns_list(self) -> None:
        tools = StrandsToolBuilder.bind([get_price])
        assert isinstance(tools, list)

    def test_bind_single_function(self) -> None:
        tools = StrandsToolBuilder.bind([get_price])
        assert len(tools) == 1
        assert tools[0].tool_name == "get_price"

    def test_bind_multiple_functions(self) -> None:
        tools = StrandsToolBuilder.bind([get_price, add])
        assert len(tools) == 2

    def test_bind_empty_list(self) -> None:
        assert StrandsToolBuilder.bind([]) == []

    def test_bind_preserves_order(self) -> None:
        tools = StrandsToolBuilder.bind([get_price, add, lookup])
        assert [t.tool_name for t in tools] == [
            "get_price",
            "add",
            "lookup",
        ]

    def test_tool_description(self):
        [tool] = StrandsToolBuilder.bind([get_price])
        assert "Get the product price" in tool.tool_spec["description"]

    def test_tool_input_schema(self):
        [tool] = StrandsToolBuilder.bind([add])
        schema = tool.tool_spec["inputSchema"]["json"]

        assert schema["properties"]["a"]["type"] == "integer"
        assert schema["properties"]["b"]["type"] == "integer"

    def test_required_and_optional_parameters(self):
        [tool] = StrandsToolBuilder.bind([greet])
        schema = tool.tool_spec["inputSchema"]["json"]

        assert "name" in schema["required"]
        assert "greeting" not in schema["required"]

    def test_bind_async_function(self):
        [tool] = StrandsToolBuilder.bind([lookup])
        assert tool.tool_name == "lookup"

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


class TestStrandsAgent:

    @pytest.fixture(autouse=True)
    def disable_system_tools(self, monkeypatch) -> None:
        monkeypatch.setattr(
            SystemToolFactory,
            "get_all",
            staticmethod(lambda agent_name=None: []),
        )

        monkeypatch.setattr(
            SystemToolFactory,
            "get_system_prompt_suffix",
            staticmethod(lambda agent_name=None: ""),
        )

    def create_wrapper(
        self,
        spec: StrandsAgentSpec,
    ) -> StrandsAgent:
        runner = Mock(spec=StrandsRunner)
        runner.name = "strands"
        runner.supports_streaming = False

        return StrandsAgent(
            spec.name,
            runner,
            spec,
        )

    def test_agent_configuration(self) -> None:
        spec = StrandsAgentSpec(
            name="assistant",
            model_factory=NoInferenceModel,
            description="A helpful assistant",
            system_prompt="Answer questions.",
        )

        agent = self.create_wrapper(spec)

        assert agent.name == "assistant"
        assert agent.runner.name == "strands"
        assert agent.agent.description == "A helpful assistant"
        assert agent.agent.system_prompt == "Answer questions."

    def test_native_agent_is_not_created_at_startup(self) -> None:
        calls = []

        def create_model() -> Model:
            calls.append("created")
            return NoInferenceModel()

        spec = StrandsAgentSpec(
            name="assistant",
            model_factory=create_model,
        )

        agent = self.create_wrapper(spec)

        assert calls == []

        agent.create_native_agent()

        assert calls == ["created"]

    def test_creates_independent_native_agents(self) -> None:
        spec = StrandsAgentSpec(
            name="assistant",
            model_factory=NoInferenceModel,
        )

        agent = self.create_wrapper(spec)

        first = agent.create_native_agent()
        second = agent.create_native_agent()

        assert first is not second
        assert first.model is not second.model
        assert first.messages is not second.messages
        assert first.state is not second.state

        first.messages.append(
            {
                "role": "user",
                "content": [{"text": "My name is John"}],
            }
        )

        assert len(first.messages) == 1
        assert second.messages == []

    def test_specification_is_copied(self) -> None:
        spec = StrandsAgentSpec(
            name="assistant",
            model_factory=NoInferenceModel,
            tools=StrandsToolBuilder.bind([get_price]),
        )

        first = self.create_wrapper(spec)
        second = self.create_wrapper(spec)

        first.attach_tool(add)

        assert first.agent is not second.agent
        assert first.agent.tools is not second.agent.tools

        assert first.get_tool_names() == [
            "get_price",
            "add",
        ]

        assert second.get_tool_names() == [
            "get_price",
        ]

        assert len(spec.tools) == 1

    def test_tool_reporting(self) -> None:
        spec = StrandsAgentSpec(
            name="assistant",
            model_factory=NoInferenceModel,
            tools=StrandsToolBuilder.bind([get_price, add]),
        )

        agent = self.create_wrapper(spec)

        assert agent.get_tool_names() == [
            "get_price",
            "add",
        ]

        assert agent.descriptor.tools == [
            "get_price",
            "add",
        ]

        assert agent.descriptor.skills[0].description == ("Get the product price.")

    def test_system_prompt_is_not_public_description(self) -> None:
        spec = StrandsAgentSpec(
            name="assistant",
            model_factory=NoInferenceModel,
            system_prompt="Private system instructions.",
        )

        agent = self.create_wrapper(spec)

        assert agent.descriptor.description == ""

    def test_override_system_prompt(self) -> None:
        spec = StrandsAgentSpec(
            name="assistant",
            model_factory=NoInferenceModel,
            system_prompt="Original instructions.",
        )

        agent = self.create_wrapper(spec)

        agent.override_system_prompt("Additional instructions.")
        agent.override_system_prompt("Additional instructions.")

        assert agent.agent.system_prompt == ("Original instructions.\n\n" "Additional instructions.")

    def test_duplicate_tool_is_rejected(self) -> None:
        spec = StrandsAgentSpec(
            name="assistant",
            model_factory=NoInferenceModel,
            tools=StrandsToolBuilder.bind([get_price]),
        )

        agent = self.create_wrapper(spec)

        with pytest.raises(ValueError, match="Duplicate tool"):
            agent.attach_tool(get_price)

    def test_native_agent_receives_tools(self) -> None:
        spec = StrandsAgentSpec(
            name="assistant",
            model_factory=NoInferenceModel,
            tools=StrandsToolBuilder.bind([add]),
        )

        agent = self.create_wrapper(spec)

        native_agent = agent.create_native_agent()

        result = native_agent.tool.add(a=3, b=4)

        assert result["status"] == "success"
        assert result["content"][0]["text"] == "7"


class TestStrandsSession:

    @staticmethod
    def create_agent() -> Agent:
        return Agent(
            model=NoInferenceModel(),
            callback_handler=None,
            background_tasks=False,
        )

    def test_empty_session(self) -> None:
        session = StrandsSession()
        agent = self.create_agent()

        session.restore("assistant", agent)

        assert agent.messages == []

    def test_save_and_restore_messages(self) -> None:
        session = StrandsSession()

        first = self.create_agent()

        first.messages.append(
            {
                "role": "user",
                "content": [{"text": "My name is John"}],
            }
        )

        session.save("assistant", first)

        second = self.create_agent()

        session.restore("assistant", second)

        assert second.messages == first.messages
        assert second.messages is not first.messages

    def test_save_and_restore_agent_state(self) -> None:
        session = StrandsSession()

        first = self.create_agent()
        first.state.set("username", "John")

        session.save("assistant", first)

        second = self.create_agent()

        session.restore("assistant", second)

        assert second.state.get("username") == "John"

    def test_snapshot_is_updated(self) -> None:
        session = StrandsSession()
        first = self.create_agent()

        first.state.set("count", 1)
        session.save("assistant", first)

        first.state.set("count", 2)
        session.save("assistant", first)

        second = self.create_agent()
        session.restore("assistant", second)

        assert second.state.get("count") == 2

    def test_agent_isolation(self) -> None:
        session = StrandsSession()

        shopping = self.create_agent()
        support = self.create_agent()

        shopping.state.set("product", "Laptop")
        support.state.set("ticket", "T001")

        session.save("shopping_agent", shopping)
        session.save("support_agent", support)

        restored_shopping = self.create_agent()
        restored_support = self.create_agent()

        session.restore("shopping_agent", restored_shopping)

        session.restore("support_agent", restored_support)

        assert restored_shopping.state.get("product") == "Laptop"

        assert restored_support.state.get("ticket") == "T001"

        assert "ticket" not in restored_shopping.state.get()
        assert "product" not in restored_support.state.get()

    def test_snapshot_isolation_after_save(self) -> None:
        session = StrandsSession()
        first = self.create_agent()

        first.state.set("cart", {"items": ["Laptop"]})

        session.save("assistant", first)

        first.state.set("cart", {"items": ["Laptop", "Mouse"]})

        second = self.create_agent()
        session.restore("assistant", second)

        assert second.state.get("cart") == {"items": ["Laptop"]}

    def test_snapshot_isolation_after_restore(self) -> None:
        session = StrandsSession()

        first = self.create_agent()
        first.state.set("username", "John")

        session.save("assistant", first)

        second = self.create_agent()
        session.restore("assistant", second)

        second.state.set("username", "David")

        third = self.create_agent()
        session.restore("assistant", third)

        assert third.state.get("username") == "John"

    def test_system_prompt_is_not_overwritten(self) -> None:
        session = StrandsSession()

        first = self.create_agent()
        first.system_prompt = "Old instructions"

        session.save("assistant", first)

        second = self.create_agent()
        second.system_prompt = "New instructions"

        session.restore("assistant", second)

        assert second.system_prompt == "New instructions"

    def test_pickle_serialization(self) -> None:
        session = StrandsSession()

        first = self.create_agent()
        first.state.set("username", "John")

        session.save("assistant", first)

        serialized = pickle.dumps(session)

        loaded = pickle.loads(serialized)

        second = self.create_agent()
        loaded.restore("assistant", second)

        assert second.state.get("username") == "John"

    def test_ak_session_creation(self) -> None:
        ak_session = Session("001")

        native_session = StrandsRunner._session(ak_session)

        assert isinstance(native_session, StrandsSession)
        assert ak_session.get("strands") is native_session

    def test_ak_session_reuse(self) -> None:
        ak_session = Session("001")

        first = StrandsRunner._session(ak_session)
        second = StrandsRunner._session(ak_session)

        assert first is second

    def test_ak_sessions_are_independent(self) -> None:
        first = StrandsRunner._session(Session("001"))
        second = StrandsRunner._session(Session("002"))

        assert first is not second

    def test_no_ak_session(self) -> None:
        assert StrandsRunner._session(None) is None

    def test_invalid_ak_session_data(self) -> None:
        ak_session = Session("001")

        ak_session.set("strands", "invalid")

        with pytest.raises(TypeError, match="Expected StrandsSession"):
            StrandsRunner._session(ak_session)

    def test_in_memory_session_store(self) -> None:
        store = InMemorySessionStore()

        ak_session = store.load("001")

        strands_session = StrandsRunner._session(ak_session)

        assert strands_session is not None

        first = self.create_agent()
        first.state.set("username", "John")

        strands_session.save("assistant", first)

        store.store(ak_session)

        loaded = store.load("001")

        restored_session = StrandsRunner._session(loaded)

        assert restored_session is not None

        second = self.create_agent()

        restored_session.restore("assistant", second)

        assert second.state.get("username") == "John"


class TestStrandsSessionLifecycle:

    def create_wrapper(self) -> StrandsAgent:
        agent = Mock(spec=StrandsAgent)
        agent.name = "assistant"

        agent.create_native_agent.side_effect = lambda: Agent(
            model=NoInferenceModel(),
            callback_handler=None,
            session_manager=None,
            background_tasks=False,
        )

        return agent

    def test_first_request(self) -> None:
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")

        native, stored = runner._prepare_session(agent, session)

        assert stored is not None
        assert native.messages == []
        assert session.get("strands") is stored

    def test_follow_up_request(self) -> None:
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")

        first, stored = runner._prepare_session(agent, session)

        first.messages.append(
            {
                "role": "user",
                "content": [{"text": "My name is Anusan"}],
            }
        )

        runner._finalize_session(agent.name, stored, first)

        second, restored = runner._prepare_session(agent, session)

        assert first is not second
        assert stored is restored
        assert second.messages == first.messages

    def test_different_sessions(self) -> None:
        runner = StrandsRunner()
        agent = self.create_wrapper()

        session_a = Session("001")
        session_b = Session("002")

        first, stored_a = runner._prepare_session(agent, session_a)

        first.messages.append(
            {
                "role": "user",
                "content": [{"text": "My name is Anusan"}],
            }
        )

        runner._finalize_session(agent.name, stored_a, first)

        second, stored_b = runner._prepare_session(agent, session_b)

        assert stored_a is not stored_b
        assert second.messages == []

    def test_stateless_execution(self) -> None:
        runner = StrandsRunner()
        agent = self.create_wrapper()

        native, stored = runner._prepare_session(agent, None)

        assert stored is None
        assert native.messages == []

        runner._finalize_session(agent.name, stored, native)

    def test_uncommitted_changes_are_not_saved(self) -> None:
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")

        first, stored = runner._prepare_session(agent, session)

        first.messages.append(
            {
                "role": "user",
                "content": [{"text": "Original message"}],
            }
        )

        runner._finalize_session(agent.name, stored, first)

        second, _ = runner._prepare_session(agent, session)

        second.messages.append(
            {
                "role": "user",
                "content": [{"text": "Uncommitted message"}],
            }
        )

        # Simulate an execution that never reaches finalization.

        third, _ = runner._prepare_session(agent, session)

        assert len(third.messages) == 1
        assert third.messages[0]["content"][0].get("text") == "Original message"


class FakeAgentResult:
    def __init__(
        self,
        stop_reason: str = "end_turn",
        text: str = "Success",
    ) -> None:
        self.stop_reason = stop_reason
        self.text = text
        self.interrupts = []

    def __str__(self) -> str:
        return self.text


class TestStrandsRunnerExecution:

    @pytest.fixture(autouse=True)
    def setup_runtime(self, monkeypatch):
        monkeypatch.setattr(Runtime, "current", staticmethod(lambda: Mock()))
        monkeypatch.setattr(Runtime, "access_gate", staticmethod(lambda: None))

    def create_wrapper(self) -> StrandsAgent:
        agent = Mock(spec=StrandsAgent)
        agent.name = "assistant"
        agent.resolve_run_options = AsyncMock(return_value={})

        agent.create_native_agent.side_effect = lambda: Agent(
            model=NoInferenceModel(),
            callback_handler=None,
            session_manager=None,
            background_tasks=False,
        )

        return agent

    @pytest.fixture
    def mock_execution(self, monkeypatch):

        async def invoke(native, content):
            native.messages.append(
                {
                    "role": "user",
                    "content": content,
                }
            )

            native.messages.append(
                {
                    "role": "assistant",
                    "content": [{"text": "Success"}],
                }
            )

            return FakeAgentResult()

        monkeypatch.setattr(Agent, "invoke_async", invoke)

    @pytest.fixture
    def mock_stream_execution(self, monkeypatch):

        async def stream(
            native: Agent,
            content: list[ContentBlock],
        ) -> AsyncGenerator[dict[str, Any], None]:

            native.messages.append(
                {
                    "role": "user",
                    "content": content,
                }
            )

            yield {"data": "Hello "}
            yield {"data": "John"}

            native.messages.append(
                {
                    "role": "assistant",
                    "content": [{"text": "Hello John"}],
                }
            )

            yield {"result": FakeAgentResult()}

        monkeypatch.setattr(Agent, "stream_async", stream)

    @pytest.mark.asyncio
    async def test_first_run(self, mock_execution):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")

        reply = await runner.run(
            agent,
            session,
            [AgentRequestText(prompt="Hello")],
        )

        native, _ = runner._prepare_session(agent, session)

        assert isinstance(reply, AgentReplyText)
        assert reply.response == "Success"
        assert len(native.messages) == 2

    @pytest.mark.asyncio
    async def test_follow_up_run(self, mock_execution):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")

        await runner.run(
            agent,
            session,
            [AgentRequestText(prompt="My name is John")],
        )

        reply = await runner.run(
            agent,
            session,
            [AgentRequestText(prompt="I need a laptop")],
        )

        native, _ = runner._prepare_session(agent, session)

        assert isinstance(reply, AgentReplyText)
        assert reply.response == "Success"
        assert len(native.messages) == 4
        assert native.messages[0]["content"][0].get("text") == ("My name is John")

    @pytest.mark.asyncio
    async def test_session_isolation(self, mock_execution):
        runner = StrandsRunner()
        agent = self.create_wrapper()

        session_a = Session("001")
        session_b = Session("002")

        await runner.run(
            agent,
            session_a,
            [AgentRequestText(prompt="My name is John")],
        )

        await runner.run(
            agent,
            session_b,
            [AgentRequestText(prompt="My name is David")],
        )

        first, _ = runner._prepare_session(agent, session_a)
        second, _ = runner._prepare_session(agent, session_b)

        assert len(first.messages) == 2
        assert len(second.messages) == 2

        assert first.messages[0]["content"][0].get("text") == ("My name is John")

        assert second.messages[0]["content"][0].get("text") == ("My name is David")

    @pytest.mark.asyncio
    async def test_failed_run_preserves_snapshot(self, mock_execution, monkeypatch):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")

        await runner.run(
            agent,
            session,
            [AgentRequestText(prompt="Original message")],
        )

        async def failed_invoke(native, content):
            native.messages.append(
                {
                    "role": "user",
                    "content": content,
                }
            )

            raise RuntimeError("Execution failed")

        monkeypatch.setattr(Agent, "invoke_async", failed_invoke)

        reply = await runner.run(
            agent,
            session,
            [AgentRequestText(prompt="Failed message")],
        )

        native, _ = runner._prepare_session(agent, session)

        assert isinstance(reply, AgentReplyText)
        assert reply.response != "Success"
        assert len(native.messages) == 2
        assert native.messages[0]["content"][0].get("text") == "Original message"

    @pytest.mark.asyncio
    async def test_framework_context(self, monkeypatch):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")

        session.set_framework_context({"cart": []})

        async def invoke(native, content):
            context = ToolContext.get().framework_context

            assert context is not None
            context["cart"].append("Laptop")

            return FakeAgentResult()

        monkeypatch.setattr(Agent, "invoke_async", invoke)

        reply = await runner.run(
            agent,
            session,
            [AgentRequestText(prompt="Add laptop")],
        )

        assert isinstance(reply, AgentReplyText)
        assert reply.response == "Success"
        assert session.get_framework_context() == {"cart": ["Laptop"]}

    @pytest.mark.asyncio
    async def test_interrupted_run(self, mock_execution, monkeypatch):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")

        await runner.run(
            agent,
            session,
            [AgentRequestText(prompt="Original message")],
        )

        async def interrupted_invoke(native, content):
            native.messages.append(
                {
                    "role": "user",
                    "content": content,
                }
            )

            return FakeAgentResult(stop_reason="interrupt")

        monkeypatch.setattr(Agent, "invoke_async", interrupted_invoke)

        reply = await runner.run(
            agent,
            session,
            [AgentRequestText(prompt="Interrupted message")],
        )

        native, _ = runner._prepare_session(agent, session)

        assert isinstance(reply, AgentReplyText)
        assert reply.response != "Success"
        assert len(native.messages) == 2

    @pytest.mark.asyncio
    async def test_successful_stream(self, mock_stream_execution):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")

        events = [
            event
            async for event in runner.stream(
                agent,
                session,
                [AgentRequestText(prompt="Hello")],
            )
        ]

        assert isinstance(events[0], MessageStart)
        assert isinstance(events[-1], MessageEnd)

        text = "".join(event.content for event in events if isinstance(event, TextDelta))

        assert text == "Hello John"

        native, _ = runner._prepare_session(agent, session)

        assert len(native.messages) == 2
        assert native.messages[-1]["content"][0].get("text") == ("Hello John")

    @pytest.mark.asyncio
    async def test_follow_up_stream(self, mock_stream_execution):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")

        for prompt in ["My name is John", "I need a laptop"]:

            async for _ in runner.stream(
                agent,
                session,
                [AgentRequestText(prompt=prompt)],
            ):
                pass

        native, _ = runner._prepare_session(agent, session)

        assert len(native.messages) == 4

        assert native.messages[0]["content"][0].get("text") == ("My name is John")

        assert native.messages[2]["content"][0].get("text") == ("I need a laptop")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "failure,expected_error",
        [
            ("exception", RuntimeError),
            ("missing_result", RuntimeError),
            ("cancelled", RuntimeError),
            ("interrupt", RuntimeError),
            ("task_cancelled", asyncio.CancelledError),
        ],
    )
    async def test_unsuccessful_stream(
        self,
        mock_execution,
        monkeypatch,
        failure,
        expected_error,
    ):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")

        reply = await runner.run(
            agent,
            session,
            [AgentRequestText(prompt="Original message")],
        )

        assert isinstance(reply, AgentReplyText)
        assert reply.response == "Success"

        async def stream(
            native: Agent,
            content: list[ContentBlock],
        ) -> AsyncGenerator[dict[str, Any], None]:

            native.messages.append(
                {
                    "role": "user",
                    "content": content,
                }
            )

            yield {"data": "Partial response"}

            if failure == "exception":
                raise RuntimeError("Stream failed")

            if failure == "task_cancelled":
                raise asyncio.CancelledError()

            if failure == "missing_result":
                return

            yield {"result": FakeAgentResult(stop_reason=failure)}

        monkeypatch.setattr(Agent, "stream_async", stream)

        with pytest.raises(expected_error):

            async for _ in runner.stream(
                agent,
                session,
                [AgentRequestText(prompt="Failed message")],
            ):
                pass

        native, _ = runner._prepare_session(agent, session)

        assert len(native.messages) == 2

        assert native.messages[0]["content"][0].get("text") == ("Original message")

    @pytest.mark.asyncio
    async def test_early_stream_closure(self, mock_execution, monkeypatch):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")

        reply = await runner.run(
            agent,
            session,
            [AgentRequestText(prompt="Original message")],
        )

        assert isinstance(reply, AgentReplyText)
        assert reply.response == "Success"

        closed = False

        async def stream(
            native: Agent,
            content: list[ContentBlock],
        ) -> AsyncGenerator[dict[str, Any], None]:

            nonlocal closed

            try:
                native.messages.append(
                    {
                        "role": "user",
                        "content": content,
                    }
                )

                yield {"data": "Partial response"}

                yield {"result": FakeAgentResult()}

            finally:
                closed = True

        monkeypatch.setattr(Agent, "stream_async", stream)

        events = runner.stream(
            agent,
            session,
            [AgentRequestText(prompt="New message")],
        )

        try:
            await anext(events)
        finally:
            await events.aclose()

        assert closed is True

        native, _ = runner._prepare_session(agent, session)

        assert len(native.messages) == 2

        assert native.messages[0]["content"][0].get("text") == ("Original message")

    @pytest.mark.asyncio
    async def test_stream_framework_context(self, monkeypatch):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")

        session.set_framework_context({"cart": []})

        async def stream(
            native: Agent,
            content: list[ContentBlock],
        ) -> AsyncGenerator[dict[str, Any], None]:

            context = ToolContext.get().framework_context

            assert context is not None

            context["cart"].append("Laptop")

            yield {"data": "Laptop added"}
            yield {"result": FakeAgentResult()}

        monkeypatch.setattr(Agent, "stream_async", stream)

        async for _ in runner.stream(
            agent,
            session,
            [AgentRequestText(prompt="Add laptop")],
        ):
            pass

        assert session.get_framework_context() == {"cart": ["Laptop"]}


@pytest.mark.asyncio
async def test_native_execution_snapshot() -> None:

    session = StrandsSession()

    first = Agent(
        model=FakeResponseModel(),
        callback_handler=None,
        background_tasks=False,
    )

    result = await first.invoke_async("My name is John")

    assert result.stop_reason == "end_turn"
    assert str(result).strip() == "Hello John"
    assert len(first.messages) == 2

    session.save("assistant", first)

    second = Agent(
        model=FakeResponseModel(),
        callback_handler=None,
        background_tasks=False,
    )

    session.restore("assistant", second)

    assert len(second.messages) == 2

    result = await second.invoke_async("I need a laptop")

    assert result.stop_reason == "end_turn"
    assert len(second.messages) == 4

    session.save("assistant", second)

    third = Agent(
        model=FakeResponseModel(),
        callback_handler=None,
        background_tasks=False,
    )

    session.restore("assistant", third)

    assert len(third.messages) == 4

    assert third.messages[0]["content"][0].get("text") == ("My name is John")


@pytest.mark.asyncio
async def test_runtime_session_persistence(monkeypatch) -> None:
    # Disable unrelated system features.
    monkeypatch.setattr(Runtime, "_system_pre_hooks", [])
    monkeypatch.setattr(Runtime, "_system_post_hooks", [])
    monkeypatch.setattr(Runtime, "access_gate", staticmethod(lambda: None))

    monkeypatch.setattr(
        SystemToolFactory,
        "get_all",
        staticmethod(lambda agent_name=None: []),
    )

    monkeypatch.setattr(
        SystemToolFactory,
        "get_system_prompt_suffix",
        staticmethod(lambda agent_name=None: ""),
    )

    store = InMemorySessionStore()
    runtime = Runtime(store, registry=Mock())

    runner = StrandsRunner()

    agent = StrandsAgent(
        name="assistant",
        runner=runner,
        spec=StrandsAgentSpec(
            name="assistant",
            model_factory=FakeResponseModel,
        ),
    )

    session = store.load("001")

    # Track actual SessionStore writes.
    store_spy = Mock(wraps=store.store)
    monkeypatch.setattr(store, "store", store_spy)

    with runtime:

        # First request: normal execution.
        reply = await runtime.run(
            agent,
            session,
            [AgentRequestText(prompt="My name is John")],
        )

        assert isinstance(reply, AgentReplyText)
        assert reply.response.strip() == "Hello John"

        store_spy.assert_called_once_with(session)

        loaded = store.load("001", strict=True)

        native, _ = runner._prepare_session(agent, loaded)

        assert len(native.messages) == 2

        store_spy.reset_mock()

        # Second request: streaming execution.
        chunks = [
            chunk
            async for chunk in runtime.stream(
                agent,
                loaded,
                [AgentRequestText(prompt="I need a laptop")],
            )
        ]

        text = "".join(chunk.delta or "" for chunk in chunks)

        assert text.strip() == "Hello John"
        assert chunks[-1].done is True

        store_spy.assert_called_once_with(loaded)

        # Restore the updated snapshot.
        loaded = store.load("001", strict=True)

        native, _ = runner._prepare_session(agent, loaded)

        assert len(native.messages) == 4

        assert native.messages[0]["content"][0].get("text") == ("My name is John")

        assert native.messages[2]["content"][0].get("text") == ("I need a laptop")


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["approved", "denied"])
@pytest.mark.parametrize("streaming", [False, True])
async def test_runtime_strands_hitl(
    monkeypatch,
    status,
    streaming,
):
    from types import SimpleNamespace

    from agentkernel.core.event import RunPaused
    from agentkernel.core.model import (
        AgentPausedReplyAny,
        AgentResumeRequestAny,
        ResumeDecision,
    )
    from agentkernel.core.paused_run import PausedRunState

    runtime = Runtime(InMemorySessionStore())
    runner = StrandsRunner()

    agent = StrandsAgent(
        name="hitl_assistant",
        runner=runner,
        spec=StrandsAgentSpec(
            name="hitl_assistant",
            model_factory=NoInferenceModel,
            description="HITL test assistant",
            system_prompt="You are a test assistant.",
            tools=[],
        ),
    )

    native_instances = []

    async def fake_invoke(native, content):
        native_instances.append(native)

        if "interruptResponse" in content[0]:
            interrupt = content[0]["interruptResponse"]

            assert interrupt["interruptId"] == "approval-001"
            assert interrupt["response"] == status

            # Verify that the previous snapshot was restored.
            assert native.messages[0]["content"][0]["text"] == ("Please approve the operation")

            native.messages.append(
                {
                    "role": "assistant",
                    "content": [{"text": status}],
                }
            )

            return FakeAgentResult(text=status)

        native.messages.append(
            {
                "role": "user",
                "content": content,
            }
        )

        result = FakeAgentResult(stop_reason="interrupt")

        result.interrupts = [
            SimpleNamespace(
                id="approval-001",
                name="approval",
                reason="Approve this operation?",
            )
        ]

        return result

    async def fake_stream(native, content):
        result = await fake_invoke(native, content)

        if result.stop_reason == "end_turn":
            yield {"data": str(result)}

        yield {"result": result}

    monkeypatch.setattr(Agent, "invoke_async", fake_invoke)
    monkeypatch.setattr(Agent, "stream_async", fake_stream)

    with runtime:
        runtime.register(agent)

        session = runtime.sessions().new("hitl-session")

        requests: list[AgentRequest] = [AgentRequestText(prompt="Please approve the operation")]
        # Phase 1: Execute and pause.
        if streaming:
            chunks = [chunk async for chunk in runtime.stream(agent, session, requests)]

            paused = next(chunk.event for chunk in chunks if isinstance(chunk.event, RunPaused))

            assert chunks[-1].done is True

        else:
            paused = await runtime.run(agent, session, requests)

            assert isinstance(paused, AgentPausedReplyAny)

        # Phase 2: Check the saved paused run.
        session = runtime.sessions().load("hitl-session")

        record = PausedRunState.get(session, paused.run_id)

        assert record is not None
        assert record.agent == agent.name
        assert record.runner == runner.name
        assert len(record.interruptions) == 1
        assert record.payload is not None

        # Phase 3: Submit the human decision.
        resume_requests: list[AgentRequest] = [
            AgentResumeRequestAny(
                run_id=paused.run_id,
                decisions=[
                    ResumeDecision(
                        id="approval-001",
                        status=status,
                    )
                ],
            )
        ]
        # Phase 4: Resume execution.
        if streaming:
            chunks = [chunk async for chunk in runtime.stream(agent, session, resume_requests)]

            response = "".join(chunk.delta or "" for chunk in chunks)

            assert response == status
            assert chunks[-1].done is True

        else:
            reply = await runtime.run(agent, session, resume_requests)

            assert isinstance(reply, AgentReplyText)
            assert reply.response == status

        # Phase 5: Verify cleanup.
        session = runtime.sessions().load("hitl-session")

        assert PausedRunState.list(session) == []

        # Verify separate native agent instances.
        assert len(native_instances) == 2
        assert native_instances[0] is not native_instances[1]
