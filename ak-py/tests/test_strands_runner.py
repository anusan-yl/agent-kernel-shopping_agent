"""Tests for Strands agent and runner integration."""

import asyncio
import json
import pickle
from collections.abc import AsyncGenerator
from copy import deepcopy
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import BaseModel
from strands import Agent, tool
from strands.models.model import Model
from strands.types.content import ContentBlock
from strands.types.tools import ToolContext as StrandsToolContext

from agentkernel.core import AccessLevel, Principal, Runtime, Session, ToolContext, ToolFilter
from agentkernel.core.builder import SessionStoreBuilder
from agentkernel.core.event import (
    MessageEnd,
    MessageStart,
    PausedInterruption,
    RunPaused,
    TextDelta,
)
from agentkernel.core.model import AgentPausedReplyAny, AgentReplyAny, AgentReplyText, AgentRequest, AgentRequestText, ResumeDecision
from agentkernel.core.paused_run import PausedRunState
from agentkernel.core.session.in_memory import InMemorySessionStore
from agentkernel.core.tool import SystemToolFactory
from agentkernel.framework.strands import strands as adapter
from agentkernel.framework.strands.strands import StrandsAgent, StrandsAgentSpec, StrandsRunner, StrandsSession, StrandsToolBuilder
from agentkernel.integration.thread import AgentThreadRequestHandler, ConversationThreadManager
from agentkernel.integration.thread.store.in_memory import InMemoryThreadStore
from agentkernel.strands import StrandsModule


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
    def __init__(self, response: str = "Hello John") -> None:
        super().__init__()
        self.response = response

    async def stream(self, *args: Any, **kwargs: Any) -> AsyncGenerator[dict[str, Any], None]:
        yield {"messageStart": {"role": "assistant"}}

        yield {"contentBlockDelta": {"delta": {"text": self.response}}}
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

    def test_authorization_module_loads(self, runtime, monkeypatch):
        gate = Mock()

        monkeypatch.setattr(
            Runtime,
            "access_gate",
            staticmethod(lambda: gate),
        )

        spec = make_spec()
        module = StrandsModule([spec])
        agent = module.get_agent(spec.name)

        assert isinstance(agent, StrandsAgent)

        gate.validate_configuration.assert_called_once_with(
            [agent],
            registry_wide=False,
        )

    def test_tracing_selects_configured_runner(
        self,
        runtime,
        monkeypatch,
    ):
        monkeypatch.setattr(
            adapter,
            "AKConfig",
            SimpleNamespace(get=lambda: SimpleNamespace(trace=SimpleNamespace(enabled=True))),
        )

        runner = StrandsRunner()
        tracer = SimpleNamespace(strands=Mock(return_value=runner), strands_realtime=Mock(return_value=None))
        factory = Mock(return_value=tracer)

        monkeypatch.setattr(adapter.Trace, "get", factory)

        module = StrandsModule([make_spec()])

        assert module.runner is runner
        assert module.realtime_runner_cls is adapter.StrandsRealtimeRunner

        factory.assert_called_once_with()
        tracer.strands.assert_called_once_with()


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

    @pytest.mark.parametrize("key", ["customer_id", "framework_context"])
    def test_unsupported_run_options(self, runtime, key):
        spec = make_spec()
        module = StrandsModule([spec])

        with pytest.raises(ValueError, match="Unsupported Strands run options"):
            module.run_options(spec, **{key: "invalid"})

    def test_structured_output_options(self, runtime):
        spec = make_spec()
        module = StrandsModule([spec])

        module.run_options(
            spec,
            structured_output_model=ProductOutput,
            structured_output_prompt="Return product details",
        )

        agent = module.get_agent(spec.name)
        assert isinstance(agent, StrandsAgent)

        assert agent.run_options == {
            "structured_output_model": ProductOutput,
            "structured_output_prompt": "Return product details",
        }

    @pytest.mark.parametrize(
        "key",
        [
            "data",
            "delta",
            "current_tool_use",
            "message",
            "result",
            "event",
            "type",
            "reasoningText",
            "citation",
        ],
    )
    def test_declared_invocation_state_rejects_collision(self, runtime, key):
        spec = make_spec()
        module = StrandsModule([spec])

        with pytest.raises(
            ValueError,
            match="Reserved Strands invocation_state keys",
        ):
            module.run_options(
                spec,
                invocation_state={key: "INVALID"},
            )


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

    def test_invalid_model_factory(self):
        spec = StrandsAgentSpec(
            name="assistant",
            model_factory=lambda: object(),  # pyright: ignore[reportArgumentType]
        )

        agent = self.create_wrapper(spec)

        with pytest.raises(TypeError, match="model_factory must return"):
            agent.create_native_agent()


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

    def test_save_and_restore_snapshot(self) -> None:
        session = StrandsSession()
        first = self.create_agent()

        first.messages.append(
            {
                "role": "user",
                "content": [{"text": "My name is John"}],
            }
        )
        first.state.set("username", "John")

        session.save("assistant", first)

        second = self.create_agent()
        session.restore("assistant", second)

        assert second.messages == first.messages
        assert second.messages is not first.messages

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

    def test_no_ak_session(self) -> None:
        assert StrandsRunner._session(None) is None

    def test_invalid_ak_session_data(self) -> None:
        ak_session = Session("001")

        ak_session.set("strands", "invalid")

        with pytest.raises(TypeError, match="Expected StrandsSession"):
            StrandsRunner._session(ak_session)


class TestStrandsSessionLifecycle:

    def create_wrapper(self) -> Mock:
        agent = Mock(spec=StrandsAgent)
        agent.name = "assistant"

        agent.create_native_agent.side_effect = lambda: Agent(
            model=NoInferenceModel(),
            callback_handler=None,
            session_manager=None,
            background_tasks=False,
        )

        return agent

    def test_stateless_execution(self) -> None:
        runner = StrandsRunner()
        agent = self.create_wrapper()

        native, stored = runner._prepare_session(agent, None)

        assert stored is None
        assert native.messages == []

        runner._finalize_session(agent.name, stored, native)


class ProductOutput(BaseModel):
    product: str
    price: int
    available: bool


class StructuredOutputModel(NoInferenceModel):
    """Produce a structured output tool call."""

    async def stream(
        self,
        messages,
        tool_specs=None,
        *args: Any,
        **kwargs: Any,
    ) -> AsyncGenerator[dict[str, Any], None]:

        assert tool_specs is not None
        assert len(tool_specs) == 1

        tool_name = tool_specs[0]["name"]

        yield {"messageStart": {"role": "assistant"}}

        yield {
            "contentBlockStart": {
                "start": {
                    "toolUse": {
                        "toolUseId": "structured-output-001",
                        "name": tool_name,
                    }
                }
            }
        }

        yield {"contentBlockDelta": {"delta": {"toolUse": {"input": ('{"product": "Laptop", ' '"price": 150000, ' '"available": true}')}}}}

        yield {"contentBlockStop": {}}

        yield {"messageStop": {"stopReason": "tool_use"}}

        yield {
            "metadata": {
                "usage": {
                    "inputTokens": 10,
                    "outputTokens": 10,
                    "totalTokens": 20,
                },
                "metrics": {"latencyMs": 1},
            }
        }


class FakeAgentResult:

    def __init__(
        self,
        stop_reason: str = "end_turn",
        text: str = "Success",
        structured_output: Any = None,
    ) -> None:
        self.stop_reason = stop_reason
        self.text = text
        self.interrupts = []
        self.structured_output = structured_output

    def __str__(self) -> str:
        return self.text


class TestStrandsRunnerExecution:

    @pytest.fixture(autouse=True)
    def setup_runtime(self, monkeypatch):
        monkeypatch.setattr(Runtime, "current", staticmethod(lambda: Mock()))
        monkeypatch.setattr(Runtime, "access_gate", staticmethod(lambda: None))

    def create_wrapper(self) -> Mock:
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
    @pytest.mark.parametrize("streaming", [False, True])
    async def test_attachments_execute_and_restore(self, streaming, mock_execution, mock_stream_execution):
        from agentkernel.core.model import AgentRequestFile, AgentRequestImage

        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("attachments")

        requests: list[AgentRequest] = [
            AgentRequestText(prompt="Describe these attachments"),
            AgentRequestImage(
                name="sample.png",
                image_data="eA==",
                mime_type="image/png",
            ),
            AgentRequestFile(
                name="sample.txt",
                file_data="eQ==",
                mime_type="text/plain",
            ),
        ]

        expected_content = [
            {"text": "Describe these attachments"},
            {
                "image": {
                    "format": "png",
                    "source": {"bytes": b"x"},
                }
            },
            {
                "document": {
                    "format": "txt",
                    "name": "Document 1",
                    "source": {"bytes": b"y"},
                }
            },
        ]

        if streaming:
            events = [event async for event in runner.stream(agent, session, requests)]
            text = "".join(event.content for event in events if isinstance(event, TextDelta))
            assert text == "Hello John"
        else:
            reply = await runner.run(agent, session, requests)
            assert isinstance(reply, AgentReplyText)
            assert reply.response == "Success"

        # A fresh native agent must restore the attachment bytes.
        restored, _ = runner._prepare_session(agent, session)
        assert len(restored.messages) == 2
        assert restored.messages[0] == {
            "role": "user",
            "content": expected_content,
        }

        # A later execution must retain the original attachments.
        follow_up: list[AgentRequest] = [AgentRequestText(prompt="Continue")]
        if streaming:
            events = [event async for event in runner.stream(agent, session, follow_up)]
            assert any(isinstance(event, TextDelta) for event in events)
        else:
            reply = await runner.run(agent, session, follow_up)
            assert isinstance(reply, AgentReplyText)
            assert reply.response == "Success"

        restored, _ = runner._prepare_session(agent, session)
        assert len(restored.messages) == 4
        assert restored.messages[0]["content"] == expected_content
        assert restored.messages[2]["content"] == [{"text": "Continue"}]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize("uri", ["http://example.com/document.txt", "https://example.com/document.txt", "s3://bucket/document.txt"])
    async def test_remote_uri_is_rejected_and_preserves_snapshot(self, streaming, uri):
        from agentkernel.core.model import AgentRequestFile

        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("remote-uri")

        session.set_framework_context({"cart": ["Laptop"]})

        native, stored = runner._prepare_session(agent, session)
        native.messages.append(
            {
                "role": "user",
                "content": [{"text": "Earlier turn"}],
            }
        )

        runner._finalize_session(agent.name, stored, native)
        previous_messages = deepcopy(native.messages)

        agent.create_native_agent.reset_mock()

        requests = [
            AgentRequestFile(
                name="document.txt",
                file_data=uri,
                mime_type="text/plain",
            )
        ]

        if streaming:
            with pytest.raises(ValueError, match="retrieve the content in your application"):
                _ = [
                    event
                    async for event in runner.stream(
                        agent,
                        session,
                        requests,
                    )
                ]
        else:
            reply = await runner.run(agent, session, requests)

            assert isinstance(reply, AgentReplyText)
            assert "retrieve the content in your application" in reply.response

        # Rejection must happen before native execution is prepared.
        agent.create_native_agent.assert_not_called()

        restored, _ = runner._prepare_session(agent, session)

        assert restored.messages == previous_messages
        assert session.get_framework_context() == {"cart": ["Laptop"]}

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

        first_reply = await runner.run(
            agent,
            session,
            [AgentRequestText(prompt="My name is John")],
        )

        native, _ = runner._prepare_session(agent, session)

        assert isinstance(first_reply, AgentReplyText)
        assert first_reply.response == "Success"
        assert len(native.messages) == 2

        reply = await runner.run(
            agent,
            session,
            [AgentRequestText(prompt="I need a laptop")],
        )

        native, _ = runner._prepare_session(agent, session)

        assert isinstance(reply, AgentReplyText)
        assert reply.response == "Success"
        assert len(native.messages) == 4
        assert native.messages[0]["content"][0].get("text") == "My name is John"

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
    async def test_failed_run_preserves_snapshot_and_context(self, mock_execution, monkeypatch):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")

        await runner.run(agent, session, [AgentRequestText(prompt="Original message")])

        session.set_framework_context({"cart": ["Laptop"]})
        attempted = False

        async def failed_invoke(native, content, **kwargs):
            nonlocal attempted

            context = ToolContext.get().framework_context
            assert context is not None

            assert context is kwargs["invocation_state"]["framework_context"]
            context["cart"].append("Phone")
            native.messages.append({"role": "user", "content": content})

            attempted = True
            raise RuntimeError("Execution failed")

        monkeypatch.setattr(Agent, "invoke_async", failed_invoke)

        reply = await runner.run(agent, session, [AgentRequestText(prompt="Failed message")])

        native, _ = runner._prepare_session(agent, session)

        assert attempted
        assert isinstance(reply, AgentReplyText)
        assert reply.response != "Success"
        assert len(native.messages) == 2
        assert native.messages[0]["content"][0].get("text") == "Original message"
        assert session.get_framework_context() == {"cart": ["Laptop"]}

    @pytest.mark.asyncio
    async def test_interrupt_without_interruptions(self, mock_execution, monkeypatch):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")

        await runner.run(
            agent,
            session,
            [AgentRequestText(prompt="Original message")],
        )
        session.set_framework_context({"cart": ["Laptop"]})

        async def interrupted_invoke(native, content, **kwargs):
            context = kwargs["invocation_state"]["framework_context"]
            context["cart"].append("Phone")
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
        assert session.get_framework_context() == {"cart": ["Laptop"]}

    @pytest.mark.asyncio
    async def test_follow_up_stream(self, mock_stream_execution):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")

        for turn, prompt in enumerate(
            ["My name is John", "I need a laptop"],
            start=1,
        ):
            events = [
                event
                async for event in runner.stream(
                    agent,
                    session,
                    [AgentRequestText(prompt=prompt)],
                )
            ]

            assert isinstance(events[0], MessageStart)
            assert isinstance(events[-1], MessageEnd)
            message_id = events[0].message_id

            for event in events:
                assert isinstance(event, (MessageStart, TextDelta, MessageEnd))
                assert event.message_id == message_id

            text = "".join(event.content for event in events if isinstance(event, TextDelta))
            assert text == "Hello John"

            native, _ = runner._prepare_session(agent, session)

            assert len(native.messages) == turn * 2
            assert native.messages[-1]["content"][0].get("text") == "Hello John"
        native, _ = runner._prepare_session(agent, session)

        assert native.messages[0]["content"][0].get("text") == "My name is John"
        assert native.messages[2]["content"][0].get("text") == "I need a laptop"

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

        reply = await runner.run(agent, session, [AgentRequestText(prompt="Original message")])

        assert isinstance(reply, AgentReplyText)
        assert reply.response == "Success"

        session.set_framework_context({"cart": ["Laptop"]})
        closed = False

        async def stream(native, content, **kwargs):
            nonlocal closed

            try:
                context = ToolContext.get().framework_context
                assert context is not None

                assert context is kwargs["invocation_state"]["framework_context"]
                context["cart"].append("Phone")
                native.messages.append({"role": "user", "content": content})

                yield {"data": "Partial response"}
                yield {"result": FakeAgentResult()}

            finally:
                closed = True

        monkeypatch.setattr(Agent, "stream_async", stream)

        events = runner.stream(agent, session, [AgentRequestText(prompt="New message")])

        try:
            assert isinstance(await anext(events), MessageStart)
        finally:
            await events.aclose()

        assert closed

        native, _ = runner._prepare_session(agent, session)

        assert len(native.messages) == 2
        assert native.messages[0]["content"][0].get("text") == "Original message"
        assert session.get_framework_context() == {"cart": ["Laptop"]}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [False, True])
    async def test_framework_context_writeback_failure(
        self,
        monkeypatch,
        caplog,
        streaming,
    ):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")

        session.set_framework_context({"cart": []})

        async def invoke(native, content, **kwargs):
            context = ToolContext.get().framework_context

            assert context is not None

            context["cart"].append("Laptop")
            context["callback"] = lambda: None

            native.messages.append({"role": "user", "content": content})
            native.messages.append(
                {
                    "role": "assistant",
                    "content": [{"text": "Laptop added"}],
                }
            )

            return FakeAgentResult(text="Laptop added")

        async def stream(native, content, **kwargs):
            result = await invoke(native, content, **kwargs)
            yield {"data": str(result)}
            yield {"result": result}

        monkeypatch.setattr(Agent, "invoke_async", invoke)
        monkeypatch.setattr(Agent, "stream_async", stream)

        requests: list[AgentRequest] = [AgentRequestText(prompt="Add laptop")]

        if streaming:
            events = [event async for event in runner.stream(agent, session, requests)]

            assert isinstance(events[0], MessageStart)
            assert isinstance(events[-1], MessageEnd)
            assert "".join(event.content for event in events if isinstance(event, TextDelta)) == "Laptop added"

            assert "framework_context write-back was skipped" in caplog.text

        else:
            reply = await runner.run(agent, session, requests)

            assert isinstance(reply, AgentReplyText)
            assert reply.response == "Laptop added"
            assert "framework context write-back failed" in caplog.text

        assert session.get_framework_context() == {"cart": []}

        native, _ = runner._prepare_session(agent, session)
        assert len(native.messages) == 2
        assert native.messages[-1]["content"][0].get("text") == "Laptop added"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [False, True])
    async def test_run_options(self, monkeypatch, streaming):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")
        requests: list[AgentRequest] = [AgentRequestText(prompt="Hello")]

        invocation_state = {"customer_id": "C001"}
        options = {
            "invocation_state": invocation_state,
            "idempotency_token": "request-001",
        }
        agent.resolve_run_options = AsyncMock(return_value=options)

        received = []

        async def invoke(native, content, **kwargs):
            assert content == [{"text": "Hello"}]
            assert kwargs == options
            assert kwargs["invocation_state"] is not invocation_state

            kwargs["invocation_state"]["agent"] = native
            received.append(kwargs["invocation_state"])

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

        agent.resolve_run_options.assert_awaited_once_with(session, requests)

        assert len(received) == 1
        assert "agent" in received[0]
        assert invocation_state == {"customer_id": "C001"}
        assert options["invocation_state"] is invocation_state
        assert options["idempotency_token"] == "request-001"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [False, True])
    async def test_framework_context(self, streaming):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")
        session.set_framework_context({"cart": []})

        options = {"invocation_state": {"customer_id": "C001"}}
        agent.resolve_run_options = AsyncMock(return_value=options)
        received = []

        @tool(context=True)
        async def add_to_cart(product: str, tool_context: StrandsToolContext) -> str:
            """Add a product to the cart."""
            state = tool_context.invocation_state
            context = state["framework_context"]

            received.append((context is ToolContext.get().framework_context, state["customer_id"], list(context["cart"])))
            context["cart"].append(product)
            return "Product added"

        class ToolCallingModel(FakeResponseModel):
            tool_called = False

            async def stream(self, *args, **kwargs):
                call_tool = not self.tool_called
                self.tool_called = True

                async for event in super().stream(*args, **kwargs):
                    if call_tool and "contentBlockDelta" in event:
                        yield {
                            "contentBlockStart": {
                                "start": {
                                    "toolUse": {
                                        "toolUseId": f"tool-{len(received)}",
                                        "name": "add_to_cart",
                                    }
                                }
                            }
                        }
                        yield {
                            "contentBlockDelta": {
                                "delta": {
                                    "toolUse": {
                                        "input": '{"product": "Laptop"}',
                                    }
                                }
                            }
                        }
                    elif call_tool and "messageStop" in event:
                        yield {"messageStop": {"stopReason": "tool_use"}}
                    else:
                        yield event

        agent.create_native_agent.side_effect = lambda: Agent(
            model=ToolCallingModel(),
            tools=[add_to_cart],
            callback_handler=None,
            background_tasks=False,
        )

        for _ in range(2):
            requests: list[AgentRequest] = [AgentRequestText(prompt="Add laptop")]
            if streaming:
                events = [event async for event in runner.stream(agent, session, requests)]
                assert isinstance(events[-1], MessageEnd)
            else:
                reply = await runner.run(agent, session, requests)
                assert isinstance(reply, AgentReplyText)
                assert reply.response == "Hello John"

        assert received == [(True, "C001", []), (True, "C001", ["Laptop"])]
        assert session.get_framework_context() == {"cart": ["Laptop", "Laptop"]}
        assert options == {"invocation_state": {"customer_id": "C001"}}

    @pytest.mark.parametrize("context", [None, {}, {"cart": []}])
    @pytest.mark.parametrize("with_state", [False, True])
    def test_framework_context_ownership(self, context, with_state):
        runner = StrandsRunner()
        options = {"invocation_state": {"customer_id": "C001", "framework_context": {"invalid": True}}} if with_state else {}
        original = deepcopy(options)

        kwargs = runner._native_run_kwargs(options, context)
        state = kwargs.get("invocation_state", {})

        if context is None:
            assert "framework_context" not in state
        else:
            assert state["framework_context"] is context

        if with_state:
            assert state["customer_id"] == "C001"
        elif context is None:
            assert "invocation_state" not in kwargs

        assert options == original

    @pytest.mark.parametrize("key", ["customer_id", "framework_context"])
    def test_unsupported_native_run_options(self, key):
        runner = StrandsRunner()

        with pytest.raises(ValueError, match="Unsupported Strands run options"):
            runner._native_run_kwargs({key: "invalid"})

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stop_reason", ["end_turn", "tool_use"])
    async def test_structured_output(self, monkeypatch, stop_reason):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")

        agent.resolve_run_options = AsyncMock(
            return_value={
                "structured_output_model": ProductOutput,
            }
        )

        async def invoke(native, content, **kwargs):
            assert kwargs["structured_output_model"] is ProductOutput

            return FakeAgentResult(
                stop_reason=stop_reason,
                structured_output=ProductOutput(
                    product="Laptop",
                    price=150000,
                    available=True,
                ),
            )

        monkeypatch.setattr(Agent, "invoke_async", invoke)

        reply = await runner.run(
            agent,
            session,
            [AgentRequestText(prompt="Get product details")],
        )

        assert isinstance(reply, AgentReplyAny)

        assert reply.content == {
            "product": "Laptop",
            "price": 150000,
            "available": True,
        }

        assert reply.prompt == "Get product details"

    @pytest.mark.asyncio
    async def test_tool_use_without_structured_output(self, monkeypatch):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")

        async def invoke(native, content, **kwargs):
            native.messages.append({"role": "user", "content": content})

            return FakeAgentResult(
                stop_reason="tool_use",
                text="Unexpected completion",
            )

        monkeypatch.setattr(Agent, "invoke_async", invoke)

        reply = await runner.run(
            agent,
            session,
            [AgentRequestText(prompt="Get product details")],
        )

        assert isinstance(reply, AgentReplyText)
        assert reply.response != "Unexpected completion"

        native, _ = runner._prepare_session(agent, session)
        assert native.messages == []

    @pytest.mark.asyncio
    async def test_native_structured_output(self):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")

        agent.create_native_agent.side_effect = lambda: Agent(
            model=StructuredOutputModel(),
            callback_handler=None,
            session_manager=None,
            background_tasks=False,
        )

        agent.resolve_run_options = AsyncMock(
            return_value={
                "structured_output_model": ProductOutput,
            }
        )

        reply = await runner.run(
            agent,
            session,
            [AgentRequestText(prompt="Get product details")],
        )

        assert isinstance(reply, AgentReplyAny)

        assert reply.content == {
            "product": "Laptop",
            "price": 150000,
            "available": True,
        }

        assert reply.prompt == "Get product details"

        native, _ = runner._prepare_session(agent, session)

        assert len(native.messages) > 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize("fail_first", [False, True])
    async def test_structured_output_resume(self, monkeypatch, streaming, fail_first):
        from copy import deepcopy

        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")
        missing_output = fail_first

        output = ProductOutput(
            product="Laptop",
            price=150000,
            available=True,
        )

        agent.resolve_run_options = AsyncMock(return_value={"structured_output_model": ProductOutput})

        async def invoke(native, content, **kwargs):
            assert kwargs["structured_output_model"] is ProductOutput

            if "interruptResponse" in content[0]:
                assert content[0]["interruptResponse"]["response"] == "approved"
                native.messages.append(
                    {
                        "role": "assistant",
                        "content": [{"text": "Resume prose"}],
                    }
                )
                return FakeAgentResult(
                    stop_reason="end_turn" if missing_output else "tool_use",
                    structured_output=None if missing_output else output,
                )

            native.messages.append({"role": "user", "content": content})

            result = FakeAgentResult(stop_reason="interrupt")
            result.interrupts = [
                SimpleNamespace(
                    id="approval-001",
                    name="approval",
                    reason="Approve this operation?",
                )
            ]
            return result

        async def stream(native, content, **kwargs):
            yield {"data": "Intermediate prose"}
            yield {"result": await invoke(native, content, **kwargs)}

        monkeypatch.setattr(Agent, "invoke_async", invoke)
        monkeypatch.setattr(Agent, "stream_async", stream)

        requests: list[AgentRequest] = [AgentRequestText(prompt="Get product details")]

        if streaming:
            events = [event async for event in runner.stream(agent, session, requests)]
            assert len(events) == 1
            paused = events[0]
            assert isinstance(paused, RunPaused)
        else:
            paused = await runner.run(agent, session, requests)
            assert isinstance(paused, AgentPausedReplyAny)

        record = PausedRunState.get(session, paused.run_id)
        assert record is not None
        original = deepcopy(record)

        decisions = [ResumeDecision(id="approval-001", status="approved")]

        async def resume_once():
            if streaming:
                return [event async for event in runner.resume_stream(agent, session, [], decisions, record)]
            return await runner.resume(agent, session, [], decisions, record)

        if fail_first:
            error = "without the requested structured output"

            if streaming:
                with pytest.raises(RuntimeError, match=error):
                    await resume_once()
            else:
                failed = await resume_once()
                assert isinstance(failed, AgentReplyText)
                assert error in failed.response

            assert PausedRunState.get(session, record.id) == original

            restored, _ = runner._prepare_session(agent, session)
            assert restored.messages == []

            missing_output = False

        result = await resume_once()
        expected_reply = AgentReplyAny.from_output(output)
        assert expected_reply is not None

        if streaming:
            assert isinstance(result, list)
            assert len(result) == 3

            start, delta, end = result

            assert isinstance(start, MessageStart)
            assert isinstance(delta, TextDelta)
            assert isinstance(end, MessageEnd)

            assert start.message_id == delta.message_id == end.message_id
            assert delta.content == str(expected_reply)
        else:
            assert isinstance(result, AgentReplyAny)
            assert result.content == expected_reply.content

        assert PausedRunState.get(session, record.id) is None

        restored, _ = runner._prepare_session(agent, session)
        assert len(restored.messages) == 2

    @pytest.mark.asyncio
    async def test_native_structured_output_stream(self):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")

        agent.create_native_agent.side_effect = lambda: Agent(
            model=StructuredOutputModel(),
            callback_handler=None,
            session_manager=None,
            background_tasks=False,
        )
        agent.resolve_run_options = AsyncMock(return_value={"structured_output_model": ProductOutput})

        events = [
            event
            async for event in runner.stream(
                agent,
                session,
                [AgentRequestText(prompt="Get product details")],
            )
        ]

        assert len(events) == 3
        assert isinstance(events[0], MessageStart)
        assert isinstance(events[1], TextDelta)
        assert isinstance(events[2], MessageEnd)
        assert events[0].message_id == events[1].message_id == events[2].message_id

        output = ProductOutput.model_validate_json(events[1].content)
        assert output.product == "Laptop"
        assert output.price == 150000
        assert output.available is True

        native, _ = runner._prepare_session(agent, session)
        assert len(native.messages) > 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize("other_agent_paused", [False, True])
    async def test_native_partial_resume(self, streaming, other_agent_paused):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("001")
        executed = []

        @tool(context=True)
        async def approve_product(
            product: str,
            tool_context: StrandsToolContext,
        ) -> str:
            """Request approval for a product."""
            response = tool_context.interrupt(
                "approval",
                reason=product,
            )

            if response == "approved":
                executed.append(product)

            return response

        class PartialResumeModel(NoInferenceModel):

            def __init__(self, prefix=""):
                super().__init__()
                self.prefix = prefix

            async def stream(self, messages, *args, **kwargs):
                yield {"messageStart": {"role": "assistant"}}

                if any("toolResult" in block for block in messages[-1]["content"]):
                    yield {"contentBlockDelta": {"delta": {"text": "Completed"}}}
                    yield {"contentBlockStop": {}}
                    stop_reason = "end_turn"

                else:
                    for product in ["Laptop", "Phone"]:
                        yield {
                            "contentBlockStart": {
                                "start": {
                                    "toolUse": {
                                        "toolUseId": f"{self.prefix}{product}",
                                        "name": "approve_product",
                                    }
                                }
                            }
                        }

                        yield {"contentBlockDelta": {"delta": {"toolUse": {"input": f'{{"product": "{product}"}}'}}}}

                        yield {"contentBlockStop": {}}

                    stop_reason = "tool_use"

                yield {"messageStop": {"stopReason": stop_reason}}

                yield {
                    "metadata": {
                        "usage": {
                            "inputTokens": 10,
                            "outputTokens": 10,
                            "totalTokens": 20,
                        },
                        "metrics": {"latencyMs": 1},
                    }
                }

        agent.create_native_agent.side_effect = lambda: Agent(
            model=PartialResumeModel(),
            tools=[approve_product],
            callback_handler=None,
            session_manager=None,
            background_tasks=False,
        )

        requests: list[AgentRequest] = [AgentRequestText(prompt="Approve both products")]

        if streaming:
            events = [event async for event in runner.stream(agent, session, requests)]
            paused = events[-1]
            assert isinstance(paused, RunPaused)
        else:
            paused = await runner.run(agent, session, requests)
            assert isinstance(paused, AgentPausedReplyAny)

        assert len(paused.interruptions) == 2
        assert executed == []

        record = PausedRunState.get(session, paused.run_id)
        assert record is not None

        other_record = None

        if other_agent_paused:
            other_agent = self.create_wrapper()
            other_agent.name = "other_assistant"

            other_agent.create_native_agent.side_effect = lambda: Agent(
                model=PartialResumeModel(prefix="other-"),
                tools=[approve_product],
                callback_handler=None,
                session_manager=None,
                background_tasks=False,
            )

            other_paused = await runner.run(other_agent, session, requests)
            assert isinstance(other_paused, AgentPausedReplyAny)
            assert len(other_paused.interruptions) == 2

            other_record = PausedRunState.get(session, other_paused.run_id)
            assert other_record is not None
            other_record = deepcopy(other_record)

            assert len(PausedRunState.list(session)) == 2
            assert executed == []

        first, second = paused.interruptions
        decisions = [ResumeDecision(id=first.id, status="approved")]

        if streaming:
            events = [event async for event in runner.resume_stream(agent, session, [], decisions, record)]
            partial = events[-1]
            assert isinstance(partial, RunPaused)
        else:
            partial = await runner.resume(agent, session, [], decisions, record)
            assert isinstance(partial, AgentPausedReplyAny)

        assert len(partial.interruptions) == 1
        assert partial.interruptions[0].id == second.id
        assert len(executed) == 1

        assert PausedRunState.get(session, record.id) is None

        if other_record is not None:
            assert PausedRunState.get(session, other_record.id) == other_record

        remaining = PausedRunState.get(session, partial.run_id)
        assert remaining is not None

        decisions = [ResumeDecision(id=second.id, status="approved")]

        if streaming:
            events = [event async for event in runner.resume_stream(agent, session, [], decisions, remaining)]

            assert not any(isinstance(event, RunPaused) for event in events)

            text = "".join(event.content for event in events if isinstance(event, TextDelta))
            assert text == "Completed"
        else:
            reply = await runner.resume(agent, session, [], decisions, remaining)
            assert isinstance(reply, AgentReplyText)
            assert reply.response == "Completed"

        assert sorted(executed) == ["Laptop", "Phone"]
        assert PausedRunState.list(session) == ([other_record] if other_record is not None else [])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize("failure", ["native", "snapshot"])
    async def test_resume_failure_preserves_pause_and_allows_retry(self, monkeypatch, streaming, failure):
        from copy import deepcopy
        from types import SimpleNamespace

        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("resume-recovery")

        agent.create_native_agent.side_effect = lambda: Agent(
            model=NoInferenceModel(),
            callback_handler=None,
            session_manager=None,
            background_tasks=False,
        )

        async def invoke(native, content, **kwargs):
            if "interruptResponse" not in content[0]:
                native.messages.append({"role": "user", "content": content})

            result = FakeAgentResult(stop_reason="interrupt")
            result.interrupts = [
                SimpleNamespace(
                    id="approval-recovery",
                    name="approval",
                    reason="Approve?",
                )
            ]
            return result

        async def stream(native, content, **kwargs):
            yield {"result": await invoke(native, content, **kwargs)}

        monkeypatch.setattr(Agent, "invoke_async", invoke)
        monkeypatch.setattr(Agent, "stream_async", stream)

        paused = await runner.run(
            agent,
            session,
            [AgentRequestText(prompt="Request approval")],
        )
        assert isinstance(paused, AgentPausedReplyAny)

        record = PausedRunState.get(session, paused.run_id)
        assert record is not None
        original = deepcopy(record)

        decisions = [
            ResumeDecision(
                id="approval-recovery",
                status="approved",
            )
        ]

        async def resume_once():
            if streaming:
                events = [event async for event in runner.resume_stream(agent, session, [], decisions, record)]
                return events[-1]

            return await runner.resume(agent, session, [], decisions, record)

        async def fail_invoke(*args, **kwargs):
            raise RuntimeError("Injected native failure")

        async def fail_stream(*args, **kwargs):
            raise RuntimeError("Injected native failure")
            yield  # Keep this an async generator.

        def fail_snapshot(*args, **kwargs):
            raise RuntimeError("Injected snapshot failure")

        # Inject failure only after the original pause exists.
        with monkeypatch.context() as patch:
            if failure == "native":
                patch.setattr(Agent, "invoke_async", fail_invoke)
                patch.setattr(Agent, "stream_async", fail_stream)
            else:
                patch.setattr(Agent, "take_snapshot", fail_snapshot)

            if streaming:
                with pytest.raises(RuntimeError, match=f"Injected {failure} failure"):
                    await resume_once()
            else:
                reply = await resume_once()
                assert isinstance(reply, AgentReplyText)
                assert "Error" in reply.response

            assert PausedRunState.get(session, record.id) == original

        # Retry after removing the injected failure.
        retried = await resume_once()

        expected_type = RunPaused if streaming else AgentPausedReplyAny
        assert isinstance(retried, expected_type)
        assert retried.run_id != record.id
        assert retried.interruptions[0].id == "approval-recovery"

        assert PausedRunState.get(session, record.id) is None
        replacement = PausedRunState.get(session, retried.run_id)
        assert replacement is not None
        assert PausedRunState.list(session) == [replacement]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("missing_output", [False, True])
    async def test_structured_stream_suppresses_prose(self, monkeypatch, missing_output):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("structured-stream")

        agent.resolve_run_options = AsyncMock(return_value={"structured_output_model": ProductOutput})

        output = ProductOutput(
            product="Laptop",
            price=150000,
            available=True,
        )

        async def stream(native, content, **kwargs):
            assert kwargs["structured_output_model"] is ProductOutput

            native.messages.append({"role": "user", "content": content})
            native.messages.append(
                {
                    "role": "assistant",
                    "content": [{"text": "Here is the product."}],
                }
            )

            yield {"data": "Here is the product."}
            yield {"result": FakeAgentResult(structured_output=None if missing_output else output)}

        monkeypatch.setattr(Agent, "stream_async", stream)

        events = []

        async def consume():
            async for event in runner.stream(
                agent,
                session,
                [AgentRequestText(prompt="Get product details")],
            ):
                events.append(event)

        if missing_output:
            with pytest.raises(
                RuntimeError,
                match="without the requested structured output",
            ):
                await consume()

            assert events == []

            restored, _ = runner._prepare_session(agent, session)
            assert restored.messages == []
        else:
            await consume()

            assert len(events) == 3
            assert isinstance(events[0], MessageStart)
            assert isinstance(events[1], TextDelta)
            assert isinstance(events[2], MessageEnd)
            assert events[0].message_id == events[1].message_id == events[2].message_id
            assert events[1].content == str(AgentReplyAny.from_output(output))

            restored, _ = runner._prepare_session(agent, session)
            assert len(restored.messages) == 2

    @pytest.mark.asyncio
    async def test_stream_rejects_invocation_state_collision(self):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("collision-check")

        agent.resolve_run_options = AsyncMock(
            return_value={
                "invocation_state": {"data": "INJECTED_VALUE"},
            }
        )

        events = []

        with pytest.raises(
            ValueError,
            match="Reserved Strands invocation_state keys",
        ):
            async for event in runner.stream(
                agent,
                session,
                [AgentRequestText(prompt="Hello")],
            ):
                events.append(event)

        assert events == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize("policy", ["ungated", "allow", "deny"])
    async def test_access_gate_tool_execution(self, streaming, policy):
        runner = StrandsRunner()
        agent = self.create_wrapper()
        session = Session("tool-policy")
        effects = []

        @tool
        def probe(product: str) -> str:
            """Record a product."""
            effects.append(product)
            return "Recorded"

        class ToolCallingModel(FakeResponseModel):
            async def stream(self, messages, *args, **kwargs):
                if any("toolResult" in block for block in messages[-1]["content"]):
                    async for event in super().stream(
                        messages,
                        *args,
                        **kwargs,
                    ):
                        yield event
                    return

                yield {"messageStart": {"role": "assistant"}}

                yield {
                    "contentBlockStart": {
                        "start": {
                            "toolUse": {
                                "toolUseId": "gated-call-001",
                                "name": "probe",
                            }
                        }
                    }
                }

                yield {
                    "contentBlockDelta": {
                        "delta": {
                            "toolUse": {
                                "input": '{"product": "Laptop"}',
                            }
                        }
                    }
                }

                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "tool_use"}}

        agent.create_native_agent.side_effect = lambda: Agent(
            model=ToolCallingModel(),
            tools=[probe],
            callback_handler=None,
            session_manager=None,
            background_tasks=False,
        )

        if policy != "ungated":
            session._publish_run(
                Principal.anonymous(),
                ToolFilter(
                    level=AccessLevel.READ,
                    allowed=(frozenset({"probe"}) if policy == "allow" else frozenset()),
                    reasons={"probe": "Write access required"},
                ),
            )

        requests: list[AgentRequest] = [AgentRequestText(prompt="Record Laptop")]

        if streaming:
            events = [
                event
                async for event in runner.stream(
                    agent,
                    session,
                    requests,
                )
            ]

            text = "".join(event.content for event in events if isinstance(event, TextDelta))
            assert text == "Hello John"
        else:
            reply = await runner.run(agent, session, requests)

            assert isinstance(reply, AgentReplyText)
            assert reply.response == "Hello John"

        native, _ = runner._prepare_session(agent, session)

        results = [block["toolResult"] for message in native.messages for block in message["content"] if "toolResult" in block]

        assert len(results) == 1
        assert effects == ([] if policy == "deny" else ["Laptop"])

        assert results[0]["status"] == ("error" if policy == "deny" else "success")

        assert results[0]["content"][0].get("text") == ("Write access required" if policy == "deny" else "Recorded")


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
        assert reply.response == "Hello John"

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
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "status,writeback_failure,repause",
    [
        ("approved", False, False),
        ("denied", False, False),
        ("approved", True, False),
        ("approved", False, True),
        ("approved", True, True),
    ],
)
async def test_runtime_strands_hitl(monkeypatch, streaming, status, writeback_failure, repause):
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
        ),
    )

    native_instances = []

    async def invoke(native, content, **kwargs):
        native_instances.append(native)
        state = kwargs["invocation_state"]
        context = state["framework_context"]

        assert context is ToolContext.get().framework_context

        if "interruptResponse" in content[0]:
            assert state["phase"] == "resume"
            assert kwargs["idempotency_token"] == "resume-request"

            second_resume = repause and len(native_instances) == 3

            assert content[0]["interruptResponse"] == {
                "interruptId": "approval-002" if second_resume else "approval-001",
                "response": status,
            }

            expected_context = "second_pending" if second_resume and not writeback_failure else "pending"

            assert context == {"status": expected_context}
            assert native.messages[0]["content"][0]["text"] == "Approve operation"

            if repause and len(native_instances) == 2:
                context["status"] = "second_pending"

                if writeback_failure:
                    context["callback"] = lambda: None

                result = FakeAgentResult(stop_reason="interrupt")
                result.interrupts = [
                    SimpleNamespace(
                        id="approval-002",
                        name="confirmation",
                        reason="Confirm again?",
                    )
                ]
                return result

            context["status"] = status

            if writeback_failure:
                context["callback"] = lambda: None

            native.messages.append({"role": "assistant", "content": [{"text": status}]})
            return FakeAgentResult(text=status)

        assert state["phase"] == "initial"
        assert kwargs["idempotency_token"] == "initial-request"
        assert context == {"status": "initial"}

        context["status"] = "pending"
        native.messages.append({"role": "user", "content": content})

        result = FakeAgentResult(stop_reason="interrupt")
        result.interrupts = [
            SimpleNamespace(
                id="approval-001",
                name="approval",
                reason="Approve?",
            )
        ]
        return result

    async def stream(native, content, **kwargs):
        result = await invoke(native, content, **kwargs)
        if result.stop_reason == "end_turn":
            yield {"data": str(result)}
        yield {"result": result}

    monkeypatch.setattr(Agent, "invoke_async", invoke)
    monkeypatch.setattr(Agent, "stream_async", stream)

    with runtime:
        runtime.register(agent)
        session = runtime.sessions().new("hitl-session")
        session.set_framework_context({"status": "initial"})

        agent.run_options.update(
            {
                "invocation_state": {"phase": "initial"},
                "idempotency_token": "initial-request",
            }
        )

        requests: list[AgentRequest] = [AgentRequestText(prompt="Approve operation")]

        if streaming:
            chunks = [c async for c in runtime.stream(agent, session, requests)]
            paused = next(c.event for c in chunks if isinstance(c.event, RunPaused))
            assert chunks[-1].done is True
        else:
            paused = await runtime.run(agent, session, requests)
            assert isinstance(paused, AgentPausedReplyAny)

        session = runtime.sessions().load("hitl-session")
        record = PausedRunState.get(session, paused.run_id)

        assert record is not None
        assert record.agent == agent.name
        assert record.runner == runner.name
        assert len(record.interruptions) == 1
        assert record.payload is not None
        assert session.get_framework_context() == {"status": "pending"}

        requests: list[AgentRequest] = [
            AgentResumeRequestAny(
                run_id=paused.run_id,
                decisions=[ResumeDecision(id="approval-001", status=status)],
            )
        ]

        agent.run_options.update(
            {
                "invocation_state": {"phase": "resume"},
                "idempotency_token": "resume-request",
            }
        )
        if repause:
            old_run_id = paused.run_id

            if streaming:
                chunks = [c async for c in runtime.stream(agent, session, requests)]
                paused = next(c.event for c in chunks if isinstance(c.event, RunPaused))
                assert chunks[-1].done is True
            else:
                paused = await runtime.run(agent, session, requests)
                assert isinstance(paused, AgentPausedReplyAny)

            session = runtime.sessions().load("hitl-session")

            assert paused.run_id != old_run_id
            assert PausedRunState.get(session, old_run_id) is None
            assert PausedRunState.get(session, paused.run_id) is not None

            expected = "pending" if writeback_failure else "second_pending"
            assert session.get_framework_context() == {"status": expected}

            with pytest.raises(ValueError, match="No paused run"):
                await runtime.run(agent, session, requests)

            assert len(native_instances) == 2

            requests: list[AgentRequest] = [
                AgentResumeRequestAny(
                    run_id=paused.run_id,
                    decisions=[ResumeDecision(id="approval-002", status=status)],
                )
            ]

        if streaming:
            chunks = [c async for c in runtime.stream(agent, session, requests)]
            assert "".join(c.delta or "" for c in chunks) == status
            assert chunks[-1].done is True
        else:
            reply = await runtime.run(agent, session, requests)
            assert isinstance(reply, AgentReplyText)
            assert reply.response == status

        session = runtime.sessions().load("hitl-session")

        assert PausedRunState.list(session) == []
        assert len(native_instances) == (3 if repause else 2)
        assert native_instances[0] is not native_instances[1]

        expected = "pending" if writeback_failure else status
        assert session.get_framework_context() == {"status": expected}

        native, _ = runner._prepare_session(agent, session)
        assert native.messages[-1]["content"][0].get("text") == status

        with pytest.raises(ValueError, match="No paused run"):
            await runtime.run(agent, session, requests)

        assert len(native_instances) == (3 if repause else 2)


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

    from agentkernel.core.config import AKConfig, _ThreadStoreConfig
    from agentkernel.core.model import BaseRunRequest, Principal
    from agentkernel.identity import IdentityProviderFactory

    monkeypatch.setattr(Runtime, "_system_pre_hooks", [])
    monkeypatch.setattr(Runtime, "_system_post_hooks", [])
    monkeypatch.setattr(Runtime, "access_gate", staticmethod(lambda: None))
    monkeypatch.setattr(SystemToolFactory, "get_all", staticmethod(lambda agent_name=None: []))
    monkeypatch.setattr(SystemToolFactory, "get_system_prompt_suffix", staticmethod(lambda agent_name=None: ""))
    monkeypatch.setattr(AKConfig.get(), "thread", _ThreadStoreConfig(type="in_memory"))

    provider = Mock()
    monkeypatch.setattr(IdentityProviderFactory, "get", classmethod(lambda cls: provider))

    session_id = f"strands-thread-{uuid4().hex}"
    principal = Principal(subject="test-user", provider="static", namespace="static")
    store = InMemorySessionStore()

    with Runtime(store):
        runner = StrandsRunner()
        module = StrandsModule(
            [
                StrandsAgentSpec(
                    name="shopping_agent",
                    model_factory=lambda: FakeResponseModel("Shopping response"),
                ),
                StrandsAgentSpec(
                    name="payment_agent",
                    model_factory=lambda: FakeResponseModel("Payment response"),
                ),
            ],
            runner=runner,
        )

        manager = ConversationThreadManager.get()
        assert manager is not None

        handler = AgentThreadRequestHandler()
        turns = [
            ("shopping_agent", "I want to buy a laptop", "Shopping response"),
            ("payment_agent", "Can I pay by card?", "Payment response"),
            ("shopping_agent", "Is the laptop available?", "Shopping response"),
            ("payment_agent", "Proceed with payment", "Payment response"),
        ]

        expected = []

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
                assert "".join(frame.get("delta") or "" for frame in frames) == response
            else:
                result = await handler._run_with_recording(request)
                assert isinstance(result, dict)
                assert result["result"] == response

            expected.extend([("user", prompt), ("assistant", response)])

            actual = []

            for message in manager.get_messages(session_id).messages:
                content = message.content
                assert isinstance(content, str)

                if message.role == "assistant":
                    content = content.rstrip("\n")

                actual.append((message.role, content))

            assert actual == expected

        loaded = store.load(session_id, strict=True)
        assert isinstance(loaded.get("strands"), StrandsSession)

        for name in ["shopping_agent", "payment_agent"]:
            agent = module.get_agent(name)
            assert isinstance(agent, StrandsAgent)
            native, _ = runner._prepare_session(agent, loaded)

            prompts = [block["text"] for message in native.messages if message["role"] == "user" for block in message["content"] if "text" in block]

            assert prompts == [prompt for agent_name, prompt, _ in turns if agent_name == name]
            assert len(native.messages) == 4


class TestStrandsResumeDecisions:

    @pytest.fixture
    def record(self):
        return PausedRunState.add(
            Session("001"),
            agent="assistant",
            runner="strands",
            interruptions=[
                PausedInterruption(id="i1", kind="input_required"),
                PausedInterruption(id="i2", kind="input_required"),
                PausedInterruption(id="i3", kind="input_required"),
            ],
        )

    def test_multiple_interruptions(self, record):
        decisions = [
            ResumeDecision(id="i1", status="approved"),
            ResumeDecision(id="i2", payload={"quantity": 2}),
            ResumeDecision(id="i3", message="Continue"),
        ]

        assert StrandsRunner._apply(decisions) == [
            {
                "interruptResponse": {
                    "interruptId": "i1",
                    "response": "approved",
                }
            },
            {
                "interruptResponse": {
                    "interruptId": "i2",
                    "response": {"quantity": 2},
                }
            },
            {
                "interruptResponse": {
                    "interruptId": "i3",
                    "response": "Continue",
                }
            },
        ]

    @pytest.mark.parametrize(
        "answer,error",
        [
            (
                {"status": "approved", "payload": {"quantity": 2}},
                "Cannot combine status and payload",
            ),
            ({}, "No response for interrupt"),
        ],
    )
    def test_invalid_response(self, record, answer, error):
        decisions = [
            ResumeDecision(id="i1", **answer),
            ResumeDecision(id="i2", status="approved"),
            ResumeDecision(id="i3", status="approved"),
        ]

        with pytest.raises(ValueError, match=error):
            StrandsRunner._apply(decisions)

    @pytest.mark.parametrize(
        "field,value,error",
        [
            ("agent", "another_agent", "another agent"),
            ("runner", "openai", "another runner"),
        ],
    )
    def test_invalid_paused_run_owner(self, record, field, value, error):
        runner = StrandsRunner()

        agent = Mock(spec=StrandsAgent)
        agent.name = "assistant"

        setattr(record, field, value)

        with pytest.raises(ValueError, match=error):
            runner._restore(agent, record)

        agent.create_native_agent.assert_not_called()

    def test_pending_pause_blocks_execution(self):
        runner = StrandsRunner()
        session = Session("001")

        agent = Mock(spec=StrandsAgent)
        agent.name = "assistant"

        PausedRunState.add(
            session,
            agent=agent.name,
            runner=runner.name,
            interruptions=[PausedInterruption(id="i1", kind="input_required")],
        )

        with pytest.raises(ValueError, match="pending"):
            runner._ensure_no_pending_run(agent, session)

    def test_resume_rejects_new_content(self):
        with pytest.raises(ValueError, match="cannot accept new content"):
            StrandsRunner._reject_unresumable([AgentRequestText(prompt="New request")])


@pytest.mark.parametrize("data_uri", [False, True])
@pytest.mark.parametrize(
    "kind,mime,format_name",
    [
        ("image", "image/png", "png"),
        ("image", "image/jpeg", "jpeg"),
        ("image", "image/gif", "gif"),
        ("image", "image/webp", "webp"),
        ("document", "application/pdf", "pdf"),
        ("document", "text/csv", "csv"),
        ("document", "application/msword", "doc"),
        (
            "document",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "docx",
        ),
        ("document", "application/vnd.ms-excel", "xls"),
        (
            "document",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "xlsx",
        ),
        ("document", "text/html", "html"),
        ("document", "text/plain", "txt"),
        ("document", "text/markdown", "md"),
    ],
)
def test_attachment_conversion(kind, mime, format_name, data_uri):
    import base64

    from agentkernel.core.model import AgentRequestFile, AgentRequestImage

    raw = b"attachment bytes"
    encoded = base64.b64encode(raw).decode()
    data = f"data:{mime};base64,{encoded}" if data_uri else encoded
    explicit_mime = None if data_uri else mime

    if kind == "image":
        request = AgentRequestImage(
            name="sample",
            image_data=data,
            mime_type=explicit_mime,
        )
    else:
        request = AgentRequestFile(
            name="sample",
            file_data=data,
            mime_type=explicit_mime,
        )

    prompt, content = StrandsRunner._process_requests([request])

    expected = {
        "format": format_name,
        "source": {"bytes": raw},
    }
    if kind == "document":
        expected["name"] = "Document 1"

    assert prompt == ""
    assert content == [{kind: expected}]


def test_attachment_conversion_preserves_order_and_prompts():
    from agentkernel.core.model import AgentRequestFile, AgentRequestImage

    prompt, content = StrandsRunner._process_requests(
        [
            AgentRequestText(prompt="Inspect these"),
            AgentRequestImage(
                name="image",
                prompt="Describe this image",
                image_data="eA==",
                mime_type="image/png",
            ),
            AgentRequestFile(
                name="first.txt",
                file_data="eA==",
                mime_type="text/plain",
            ),
            AgentRequestFile(
                name="second.txt",
                file_data="eA==",
                mime_type="text/plain",
            ),
        ]
    )

    assert prompt == "Inspect these\nDescribe this image"
    assert content == [
        {"text": "Inspect these"},
        {"text": "Describe this image"},
        {"image": {"format": "png", "source": {"bytes": b"x"}}},
        {
            "document": {
                "format": "txt",
                "name": "Document 1",
                "source": {"bytes": b"x"},
            }
        },
        {
            "document": {
                "format": "txt",
                "name": "Document 2",
                "source": {"bytes": b"x"},
            }
        },
    ]


@pytest.mark.parametrize("kind", ["image", "document"])
@pytest.mark.parametrize(
    "data,mime,error",
    [
        ("", "image/png", "empty"),
        ("eA==", None, "mime_type is required"),
        ("%%%", "image/png", "invalid base64"),
        ("https://example.com/file", None, "retrieve the content"),
        ("S3://bucket/file", None, "retrieve the content"),
        ("data:image/png,eA==", None, "must be base64"),
        ("data:;base64,eA==", None, "mime_type is required"),
        ("data:image/png;base64,", None, "empty"),
        ("eA==", "application/octet-stream", "Unsupported"),
    ],
)
def test_attachment_conversion_rejects_invalid_input(kind, data, mime, error):
    from agentkernel.core.model import AgentRequestFile, AgentRequestImage

    if kind == "image":
        request = AgentRequestImage(name="sample", image_data=data, mime_type=mime)
    else:
        request = AgentRequestFile(name="sample", file_data=data, mime_type=mime)

    with pytest.raises(ValueError, match=error):
        StrandsRunner._process_requests([request])


def test_attachment_data_uri_mime_type_wins():
    from agentkernel.core.model import AgentRequestImage

    request = AgentRequestImage(name="sample", image_data="data:image/png;base64,eA==", mime_type="image/jpeg")

    _, content = StrandsRunner._process_requests([request])

    assert content == [{"image": {"format": "png", "source": {"bytes": b"x"}}}]


def test_attachment_mime_type_parameters_are_ignored():
    from agentkernel.core.model import AgentRequestFile

    request = AgentRequestFile(name="sample", file_data="eA==", mime_type="text/plain; charset=utf-8")

    _, content = StrandsRunner._process_requests([request])

    assert content == [{"document": {"format": "txt", "name": "Document 1", "source": {"bytes": b"x"}}}]


@pytest.mark.asyncio
async def test_shared_multimodal_attachment_lifecycle(runtime, monkeypatch):
    """The shared pre-hook stores the attachment and the agent reads it back through analyze_attachments."""
    from agentkernel.core.config import AKConfig
    from agentkernel.core.model import AgentRequestImage
    from agentkernel.core.multimodal.storage.in_memory import InMemoryAttachmentStore

    def llm_response(content):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    describe = AsyncMock(return_value=llm_response("A red square."))
    analyze = Mock(return_value=llm_response("The square is 10px wide."))
    monkeypatch.setattr("litellm.acompletion", describe)
    monkeypatch.setattr("litellm.completion", analyze)
    monkeypatch.setattr(AKConfig.get().multimodal, "enabled", True)
    monkeypatch.setattr(AKConfig.get().multimodal, "storage_type", "in_memory")
    monkeypatch.setattr(InMemoryAttachmentStore, "_attachments", {})
    monkeypatch.setattr(InMemoryAttachmentStore, "_index", {})
    monkeypatch.setattr(Runtime, "_system_pre_hooks", None)  # rebuild the hooks with multimodal enabled

    received = []
    offered_tools = []

    class AnalyzingModel(FakeResponseModel):
        """Calls analyze_attachments with the stored ID, then answers."""

        async def stream(self, messages, tool_specs=None, *args, **kwargs):
            received.append(deepcopy(messages))
            offered_tools.append([spec["name"] for spec in tool_specs or []])
            if len(received) > 1:
                async for event in super().stream():
                    yield event
                return

            [attachment_id] = InMemoryAttachmentStore._index[session.id]
            tool_input = json.dumps({"attachment_ids": [attachment_id], "prompt": "How wide is it?"})
            yield {"messageStart": {"role": "assistant"}}
            yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": "tool-1", "name": "analyze_attachments"}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": tool_input}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}

    spec = StrandsAgentSpec(name="vision", description="Vision agent", model_factory=lambda: AnalyzingModel("It is 10px wide."))
    agent = StrandsModule([spec]).get_agent("vision")
    session = Session("multimodal-lifecycle")

    reply = await runtime.run(
        agent,
        session,
        [
            AgentRequestText(prompt="How wide is this?"),
            AgentRequestImage(name="square.png", image_data="aW1n", mime_type="image/png"),
        ],
    )

    assert isinstance(reply, AgentReplyText)
    assert reply.response == "It is 10px wide."

    # Described once, then stored with its description.
    describe.assert_awaited_once()
    [attachment_id] = InMemoryAttachmentStore._index[session.id]
    [stored] = InMemoryAttachmentStore._attachments.values()
    assert (stored["data"], stored["mime_type"], stored["description"]) == ("aW1n", "image/png", "A red square.")

    # The model gets the ID and description as text, never the inline image.
    assert "analyze_attachments" in offered_tools[0]
    [block] = received[0][0]["content"]
    assert set(block) == {"text"}
    assert "How wide is this?" in block["text"]
    assert f"{attachment_id}: A red square." in block["text"]
    assert "aW1n" not in block["text"]

    # The tool reads the stored bytes back and its answer reaches the model.
    analyze.assert_called_once()
    parts = analyze.call_args.kwargs["messages"][0]["content"]
    assert parts[0]["text"] == "How wide is it?"
    assert parts[1]["image_url"]["url"] == "data:image/png;base64,aW1n"
    tool_result = received[1][-1]["content"][0]["toolResult"]
    assert tool_result["status"] == "success"
    assert tool_result["content"] == [{"text": "The square is 10px wide."}]
