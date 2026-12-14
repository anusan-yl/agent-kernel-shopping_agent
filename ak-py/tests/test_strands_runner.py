from types import SimpleNamespace
from unittest.mock import Mock, AsyncMock


import pytest

from agentkernel.core.builder import SessionStoreBuilder
from agentkernel.core.runtime import Runtime
from agentkernel.core import Session
from agentkernel.core.model import AgentRequest, AgentRequestText
from agentkernel.framework.strands import strands as adapter
from agentkernel.framework.strands.strands import (
    StrandsAgent,
    StrandsRunner,
)
from agentkernel.strands import StrandsAgentSpec, StrandsModule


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
