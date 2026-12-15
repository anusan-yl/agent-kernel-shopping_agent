"""Tests for Strands agent and runner integration."""

import asyncio
import pickle
from collections.abc import AsyncGenerator
from copy import deepcopy
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from strands import Agent
from strands.models.model import Model
from strands.types.content import ContentBlock

from agentkernel.core import Runtime, Session, ToolContext
from agentkernel.core.builder import SessionStoreBuilder
from agentkernel.core.event import MessageEnd, MessageStart, TextDelta
from agentkernel.core.model import AgentReplyText, AgentRequest, AgentRequestText
from agentkernel.core.runtime import Runtime
from agentkernel.core.session.in_memory import InMemorySessionStore
from agentkernel.core.tool import SystemToolFactory
from agentkernel.framework.strands import strands as adapter
from agentkernel.framework.strands.strands import StrandsAgent, StrandsAgentSpec, StrandsRunner, StrandsSession, StrandsToolBuilder
from agentkernel.integration.thread import AgentThreadRequestHandler, ConversationThreadManager
from agentkernel.integration.thread.store.in_memory import InMemoryThreadStore
from agentkernel.strands import StrandsAgentSpec, StrandsModule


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


class FakeResponseModel(NoInferenceModel):

    async def stream(self, *args: Any, **kwargs: Any) -> AsyncGenerator[dict[str, Any], None]:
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


@pytest.fixture
def runtime(monkeypatch):
    monkeypatch.setattr(
        adapter,
        "AKConfig",
        SimpleNamespace(get=lambda: SimpleNamespace(trace=SimpleNamespace(enabled=False))),
    )

    with Runtime(SessionStoreBuilder.build()) as runtime:
        yield runtime


def make_spec(name="strands_agent"):
    return StrandsAgentSpec(
        name=name,
        description="Test Strands agent",
        model_factory=Mock(side_effect=AssertionError("Native model must not be created during registration")),
    )


class TestStrandsModule:
    """Framework-specific Strands module behavior."""

    def test_module_registration(self, runtime):
        spec = make_spec()
        module = StrandsModule([spec])

        agent = module.get_agent(spec.name)
        assert isinstance(agent, StrandsAgent)
        assert isinstance(module.runner, StrandsRunner)
        assert agent.runner is module.runner
        assert runtime.agents()[spec.name] is agent
        assert agent.descriptor.description == spec.description

        assert isinstance(spec.model_factory, Mock)
        spec.model_factory.assert_not_called()

    def test_custom_runner(self, runtime):
        spec = make_spec()
        runner = StrandsRunner()

        module = StrandsModule([spec], runner=runner)

        agent = module.get_agent(spec.name)

        assert isinstance(agent, StrandsAgent)
        assert module.runner is runner
        assert agent.runner is runner

    def test_hooks_resolve_through_specification(self, runtime):
        spec = make_spec()
        module = StrandsModule([spec])

        pre_hook = Mock()
        post_hook = Mock()

        result = module.pre_hook(spec, [pre_hook]).post_hook(spec, [post_hook])

        agent = module.get_agent(spec.name)

        assert result is module
        assert isinstance(agent, StrandsAgent)
        assert agent.pre_hooks == [pre_hook]
        assert agent.post_hooks == [post_hook]

    def test_invalid_agent_type(self, runtime):
        with pytest.raises(TypeError, match="StrandsAgentSpec"):
            StrandsModule([object()])  # type: ignore[arg-type]

    @pytest.mark.parametrize("name", ["", "   "])
    def test_invalid_agent_name(self, runtime, name):
        with pytest.raises(ValueError, match="non-empty name"):
            StrandsModule([make_spec(name)])

    def test_unsupported_authorization(self, runtime, monkeypatch):
        monkeypatch.setattr(
            Runtime,
            "access_gate",
            staticmethod(lambda: object()),
        )

        with pytest.raises(
            PermissionError,
            match="authorization is not supported",
        ):
            StrandsModule([make_spec()])

    def test_unsupported_tracing(self, runtime, monkeypatch):
        monkeypatch.setattr(
            adapter,
            "AKConfig",
            SimpleNamespace(get=lambda: SimpleNamespace(trace=SimpleNamespace(enabled=True))),
        )

        with pytest.raises(
            NotImplementedError,
            match="tracing is not supported",
        ):
            StrandsModule([make_spec()])


class TestStrandsRunOptions:

    def test_declared_run_options(self, runtime):
        spec = make_spec()
        module = StrandsModule([spec])

        module.run_options(
            spec,
            invocation_state={"environment": "test"},
            idempotency_token="request-001",
        )

        agent = module.get_agent(spec.name)
        assert isinstance(agent, StrandsAgent)

        assert agent.run_options == {
            "invocation_state": {"environment": "test"},
            "idempotency_token": "request-001",
        }

        assert isinstance(spec.model_factory, Mock)
        spec.model_factory.assert_not_called()

    @pytest.mark.parametrize(
        "key",
        [
            "prompt",
            "callback_handler",
            "structured_output_model",
            "structured_output_prompt",
        ],
    )
    def test_reserved_run_options(self, runtime, key):
        spec = make_spec()
        module = StrandsModule([spec])

        with pytest.raises(ValueError, match=key):
            module.run_options(spec, **{key: object()})

        agent = module.get_agent(spec.name)

        assert isinstance(agent, StrandsAgent)
        assert agent.run_options == {}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("async_factory", [False, True])
    async def test_dynamic_run_options(self, runtime, async_factory):
        spec = make_spec()
        module = StrandsModule([spec])

        module.run_options(
            spec,
            invocation_state={"environment": "static"},
            idempotency_token="request-001",
        )

        agent = module.get_agent(spec.name)
        assert isinstance(agent, StrandsAgent)

        session = Session("001")

        requests: list[AgentRequest] = [AgentRequestText(prompt="Hello")]

        dynamic_options = {
            "invocation_state": {"environment": "dynamic"},
        }

        if async_factory:
            factory = AsyncMock(return_value=dynamic_options)
        else:
            factory = Mock(return_value=dynamic_options)

        agent.run_options_factory = factory

        options = await agent.resolve_run_options(session, requests)

        assert options == {
            "invocation_state": {"environment": "dynamic"},
            "idempotency_token": "request-001",
        }

        assert agent.run_options == {
            "invocation_state": {"environment": "static"},
            "idempotency_token": "request-001",
        }

        if async_factory:
            assert isinstance(factory, AsyncMock)
            factory.assert_awaited_once_with(agent, session, requests)
        else:
            factory.assert_called_once_with(agent, session, requests)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "key",
        [
            "prompt",
            "callback_handler",
            "structured_output_model",
            "structured_output_prompt",
        ],
    )
    async def test_dynamic_reserved_run_options(self, runtime, key):
        spec = make_spec()
        module = StrandsModule([spec])

        agent = module.get_agent(spec.name)
        assert isinstance(agent, StrandsAgent)

        session = Session("001")
        requests: list[AgentRequest] = [AgentRequestText(prompt="Hello")]

        factory = Mock(return_value={key: object()})
        agent.run_options_factory = factory

        with pytest.raises(ValueError, match=key):
            await agent.resolve_run_options(session, requests)

        factory.assert_called_once_with(agent, session, requests)

        assert agent.run_options == {}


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

        async def invoke(native, content, **kwargs):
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

        async def stream(native: Agent, content: list[ContentBlock], **kwargs) -> AsyncGenerator[dict[str, Any], None]:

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
    async def test_stream_framework_context_writeback_failure(
        self,
        monkeypatch,
        caplog,
    ):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")

        session.set_framework_context({"cart": []})

        async def stream(native: Agent, content: list[ContentBlock], **kwargs) -> AsyncGenerator[dict[str, Any], None]:
            context = ToolContext.get().framework_context

            assert context is not None

            context["cart"].append("Laptop")
            context["callback"] = lambda: None

            yield {"data": "Laptop added"}
            yield {"result": FakeAgentResult()}

        monkeypatch.setattr(Agent, "stream_async", stream)

        events = [
            event
            async for event in runner.stream(
                agent,
                session,
                [AgentRequestText(prompt="Add laptop")],
            )
        ]

        assert isinstance(events[0], MessageStart)
        assert isinstance(events[-1], MessageEnd)

        assert "".join(event.content for event in events if isinstance(event, TextDelta)) == "Laptop added"

        assert session.get_framework_context() == {"cart": []}

        assert "framework_context write-back was skipped" in caplog.text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [False, True])
    async def test_resolved_run_options(self, monkeypatch, streaming):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")
        requests: list[AgentRequest] = [AgentRequestText(prompt="Hello")]

        options = {
            "invocation_state": {"customer_id": "C001"},
            "idempotency_token": "request-001",
        }

        agent.resolve_run_options = AsyncMock(return_value=options)

        received = []

        async def invoke(native, content, **kwargs):
            received.append((content, kwargs))
            return FakeAgentResult()

        async def stream(native, content, **kwargs):
            received.append((content, kwargs))
            yield {"data": "Success"}
            yield {"result": FakeAgentResult()}

        monkeypatch.setattr(Agent, "invoke_async", invoke)
        monkeypatch.setattr(Agent, "stream_async", stream)

        if streaming:
            events = [event async for event in runner.stream(agent, session, requests)]
            assert events
        else:
            reply = await runner.run(agent, session, requests)

            assert isinstance(reply, AgentReplyText)
            assert reply.response == "Success"

        agent.resolve_run_options.assert_awaited_once_with(session, requests)

        assert received == [
            (
                [{"text": "Hello"}],
                {
                    "invocation_state": {"customer_id": "C001"},
                    "idempotency_token": "request-001",
                },
            )
        ]

        assert options == {
            "invocation_state": {"customer_id": "C001"},
            "idempotency_token": "request-001",
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [False, True])
    async def test_invocation_state_mutation_protection(self, monkeypatch, streaming):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")

        requests: list[AgentRequest] = [AgentRequestText(prompt="Hello")]

        invocation_state = {"customer_id": "C001"}
        options = {"invocation_state": invocation_state}

        agent.resolve_run_options = AsyncMock(return_value=options)

        received = []

        async def invoke(native, content, **kwargs):
            state = kwargs["invocation_state"]
            received.append(state)

            # Simulate native Strands mutation.
            state["agent"] = native

            return FakeAgentResult()

        async def stream(native, content, **kwargs):
            result = await invoke(native, content, **kwargs)
            yield {"data": "Success"}
            yield {"result": result}

        monkeypatch.setattr(Agent, "invoke_async", invoke)
        monkeypatch.setattr(Agent, "stream_async", stream)

        if streaming:
            events = [event async for event in runner.stream(agent, session, requests)]

            assert isinstance(events[0], MessageStart)
            assert isinstance(events[-1], MessageEnd)

            assert "".join(event.content for event in events if isinstance(event, TextDelta)) == "Success"

        else:
            reply = await runner.run(agent, session, requests)

            assert isinstance(reply, AgentReplyText)
            assert reply.response == "Success"

        assert len(received) == 1
        assert "agent" in received[0]
        assert invocation_state == {"customer_id": "C001"}
        assert received[0] is not invocation_state
        assert options["invocation_state"] is invocation_state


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
@pytest.mark.parametrize("with_run_options", [False, True])
async def test_runtime_strands_hitl(
    monkeypatch,
    status,
    streaming,
    with_run_options,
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
    received_options = []

    if with_run_options:
        agent.run_options.update(
            {
                "invocation_state": {"phase": "initial"},
                "idempotency_token": "initial-request",
            }
        )

    native_instances = []

    async def fake_invoke(native, content, **kwargs):
        native_instances.append(native)
        received_options.append(deepcopy(kwargs))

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

    async def fake_stream(native, content, **kwargs):
        result = await fake_invoke(native, content, **kwargs)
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

        if with_run_options:
            agent.run_options.update(
                {
                    "invocation_state": {"phase": "resume"},
                    "idempotency_token": "resume-request",
                }
            )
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
        if with_run_options:
            assert received_options == [
                {
                    "invocation_state": {"phase": "initial"},
                    "idempotency_token": "initial-request",
                },
                {
                    "invocation_state": {"phase": "resume"},
                    "idempotency_token": "resume-request",
                },
            ]
        else:
            assert received_options == [{}, {}]


@pytest.fixture
def isolated_thread_store(monkeypatch):
    monkeypatch.setattr(InMemoryThreadStore, "_threads", {})
    monkeypatch.setattr(InMemoryThreadStore, "_messages", {})

    ConversationThreadManager.reset()

    try:
        yield
    finally:
        ConversationThreadManager.reset()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_strands_multi_agent_thread_order(monkeypatch, streaming, isolated_thread_store):
    import json
    from uuid import uuid4

    from agentkernel.core.config import (
        AKConfig,
        _ThreadStoreConfig,
    )
    from agentkernel.core.model import (
        BaseRunRequest,
        Principal,
    )
    from agentkernel.identity import IdentityProviderFactory
    from agentkernel.strands import StrandsModule

    # Disable unrelated system features.
    monkeypatch.setattr(Runtime, "_system_pre_hooks", [])
    monkeypatch.setattr(Runtime, "_system_post_hooks", [])
    monkeypatch.setattr(
        Runtime,
        "access_gate",
        staticmethod(lambda: None),
    )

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

    # Enable AK Conversation Thread Support.
    monkeypatch.setattr(
        AKConfig.get(),
        "thread",
        _ThreadStoreConfig(type="in_memory"),
    )

    # Supply a test identity provider.
    provider = Mock()

    monkeypatch.setattr(
        IdentityProviderFactory,
        "get",
        classmethod(lambda cls: provider),
    )

    class ThreadResponseModel(FakeResponseModel):

        def __init__(self, response):
            super().__init__()
            self.response = response

        async def stream(self, *args, **kwargs):
            async for event in super().stream(*args, **kwargs):
                if "contentBlockDelta" in event:
                    event = {"contentBlockDelta": {"delta": {"text": self.response}}}

                yield event

    session_id = f"strands-thread-{uuid4().hex}"

    principal = Principal(
        subject="test-user",
        provider="static",
        namespace="static",
    )

    session_store = InMemorySessionStore()

    with Runtime(session_store) as runtime:

        runner = StrandsRunner()

        module = StrandsModule(
            [
                StrandsAgentSpec(
                    name="shopping_agent",
                    model_factory=lambda: ThreadResponseModel("Shopping response"),
                ),
                StrandsAgentSpec(
                    name="payment_agent",
                    model_factory=lambda: ThreadResponseModel("Payment response"),
                ),
            ],
            runner=runner,
        )

        manager = ConversationThreadManager.get()

        assert manager is not None

        handler = AgentThreadRequestHandler()

        turns = [
            (
                "shopping_agent",
                "I want to buy a laptop",
                "Shopping response",
            ),
            (
                "payment_agent",
                "Can I pay by card?",
                "Payment response",
            ),
            (
                "shopping_agent",
                "Is the laptop available?",
                "Shopping response",
            ),
            (
                "payment_agent",
                "Proceed with payment",
                "Payment response",
            ),
        ]

        expected = []

        # Execute four sequential turns using the same AK session.
        for agent_name, prompt, response in turns:

            request = BaseRunRequest(
                session_id=session_id,
                agent=agent_name,
                prompt=prompt,
                principal=principal,
                thread_name="Shopping conversation",
            )

            if streaming:

                generator = await handler._stream_with_recording(request)

                frames = [json.loads(frame.removeprefix("data: ").strip()) async for frame in generator]

                assert not any(frame.get("error") for frame in frames)

                assert frames[-1]["done"] is True

                text = "".join(frame.get("delta") or "" for frame in frames)

                assert text == response

            else:
                result = await handler._run_with_recording(request)

                assert isinstance(result, dict)

                text = result["result"]
                assert isinstance(text, str)
                assert text.rstrip("\n") == response

            expected.extend(
                [
                    ("user", prompt),
                    ("assistant", response),
                ]
            )

            # Verify chronological history after every turn.
            actual = []

            for message in manager.get_messages(session_id).messages:
                content = message.content

                assert isinstance(content, str)

                if message.role == "assistant":
                    content = content.rstrip("\n")

                actual.append((message.role, content))

            assert actual == expected

        # Verify all eight messages are recorded.
        messages = manager.get_messages(session_id).messages

        assert len(messages) == 8

        # Reload the saved AK session.
        loaded = session_store.load(
            session_id,
            strict=True,
        )

        strands_session = loaded.get("strands")

        assert isinstance(
            strands_session,
            StrandsSession,
        )

        # Restore each native agent independently.
        shopping_agent = module.get_agent("shopping_agent")
        payment_agent = module.get_agent("payment_agent")

        assert isinstance(shopping_agent, StrandsAgent)
        assert isinstance(payment_agent, StrandsAgent)

        shopping, _ = runner._prepare_session(
            shopping_agent,
            loaded,
        )

        payment, _ = runner._prepare_session(
            payment_agent,
            loaded,
        )

        def user_prompts(native):
            return [block["text"] for message in native.messages if message["role"] == "user" for block in message["content"] if "text" in block]

        assert user_prompts(shopping) == [
            "I want to buy a laptop",
            "Is the laptop available?",
        ]

        assert user_prompts(payment) == [
            "Can I pay by card?",
            "Proceed with payment",
        ]

        assert len(shopping.messages) == 4
        assert len(payment.messages) == 4
