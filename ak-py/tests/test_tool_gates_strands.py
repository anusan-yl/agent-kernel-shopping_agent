"""Strands gating through Runtime and static authorization; no live LLM."""

import json
from agentkernel.sandbox import principal
import pytest
from pydantic import BaseModel
from collections.abc import AsyncGenerator


from strands import tool
from strands.models.model import Model
from strands.types.tools import ToolContext as StrandsToolContext
from strands.types.streaming import StreamEvent as NativeStreamEvent


from agentkernel.core import Principal, Runtime, ToolContext, ToolFilter
from agentkernel.core.config import AKConfig
from agentkernel.core.event import RunPaused
from agentkernel.core.model import AgentReplyAny, AgentRequestText, AgentResumeRequestAny, ResumeDecision, AgentRequest, AgentPausedReplyAny
from agentkernel.core.paused_run import PausedRunState
from agentkernel.core.registry import AgentNotFoundError
from agentkernel.core.session.in_memory import InMemorySessionStore
from agentkernel.core.tool import SystemToolFactory
from agentkernel.strands import (
    StrandsAgentSpec,
    StrandsModule,
    StrandsToolBuilder,
)
from agentkernel.framework.strands.strands import StrandsAgent

ALICE = Principal(
    subject="alice",
    provider="oidc",
    namespace="https://issuer.example",
    groups=["support"],
)

PROMPT: list[AgentRequest] = [AgentRequestText(prompt="Process order 7")]


class Scripted(Model):
    """Generate local tool calls, followed by a final answer."""

    def __init__(self, calls, shown=None):
        self.shown = shown if shown is not None else []
        self.calls = calls
        self.config = {"model_id": "scripted"}

    def update_config(self, **kwargs):
        self.config.update(kwargs)

    def get_config(self):
        return self.config

    def structured_output(self, *args, **kwargs):
        raise AssertionError("Legacy structured_output method is not expected")

    async def stream(
        self,
        messages,
        tool_specs=None,
        *args,
        **kwargs,
    ) -> AsyncGenerator[NativeStreamEvent, None]:
        self.shown.append([spec["name"] for spec in tool_specs or []])

        # Existing stream body continues here.
        yield {"messageStart": {"role": "assistant"}}

        if any("toolResult" in block for block in messages[-1]["content"]):
            yield {
                "contentBlockDelta": {
                    "delta": {"text": "done"},
                }
            }
            reason = "end_turn"
        else:
            for index, (name, arguments) in enumerate(self.calls):
                yield {
                    "contentBlockStart": {
                        "start": {
                            "toolUse": {
                                "toolUseId": f"call-{index}",
                                "name": name,
                            }
                        }
                    }
                }

                yield {
                    "contentBlockDelta": {
                        "delta": {
                            "toolUse": {
                                "input": json.dumps(arguments),
                            }
                        }
                    }
                }

                yield {"contentBlockStop": {}}

            reason = "tool_use"

        yield {"messageStop": {"stopReason": reason}}


class Receipt(BaseModel):
    status: str


@pytest.fixture(autouse=True)
def isolated_system_features(monkeypatch):
    monkeypatch.setattr(Runtime, "_system_pre_hooks", [])
    monkeypatch.setattr(Runtime, "_system_post_hooks", [])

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

    monkeypatch.setattr(AKConfig.get().trace, "enabled", False)


def configure(authorization, level):
    authorization(
        grants=[
            {
                "subjects": ["group:support"],
                "agents": ["billing"],
                "level": level,
            }
        ],
        tools=[
            {
                "agent": "billing",
                "tiers": {"refund": "admin"},
            }
        ],
    )


def billing(tools, calls, shown=None):
    module = StrandsModule(
        [
            StrandsAgentSpec(
                name="billing",
                model_factory=lambda: Scripted(calls, shown),
                tools=tools,
            )
        ]
    )

    agent = module.get_agent("billing")
    assert isinstance(agent, StrandsAgent)

    return module, agent


async def execute(runtime, agent, session, requests, streaming):
    if streaming:
        chunks = [
            chunk
            async for chunk in runtime.stream(
                agent,
                session,
                requests,
                principal=ALICE,
            )
        ]

        assert chunks[-1].done is True
        assert not any(chunk.error for chunk in chunks)
        return chunks

    return await runtime.run(
        agent,
        session,
        requests,
        principal=ALICE,
    )


def results(agent, session):
    native, _ = agent.runner._prepare_session(agent, session)

    return [block["toolResult"] for message in native.messages for block in message["content"] if "toolResult" in block]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("level", ["write", "admin"])
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_runtime_policy_controls_bound_tools(
    authorization,
    streaming,
    level,
    asynchronous,
):
    configure(authorization, level)
    effects = []

    def refund(order_id: str) -> str:
        """Refund an order."""
        principal = ToolContext.get().principal
        assert principal is not None
        assert principal.subject == "alice"
        effects.append(order_id)
        return "refunded"

    async def async_refund(order_id: str) -> str:
        """Refund an order asynchronously."""
        return refund(order_id)

    tools = StrandsToolBuilder.bind(
        [async_refund if asynchronous else refund],
        name="refund",
    )

    shown = []

    with Runtime(InMemorySessionStore()) as runtime:
        _, agent = billing(
            tools,
            [("refund", {"order_id": "7"})],
            shown,
        )

        session = runtime.sessions().new("policy")
        await execute(runtime, agent, session, PROMPT, streaming)
        result = results(agent, session)[0]

    assert shown

    assert all(("refund" in names) == (level == "admin") for names in shown)

    assert agent.get_tool_names() == ["refund"]

    assert effects == (["7"] if level == "admin" else [])

    assert result["status"] == ("success" if level == "admin" else "error")

    expected = "refunded" if level == "admin" else "requires level admin"

    assert expected in result["content"][0]["text"]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("failure", ["unknown", "filter_failure"])
async def test_gate_fails_closed(
    authorization,
    monkeypatch,
    streaming,
    failure,
):
    configure(authorization, "admin")
    effects = []

    @tool
    def refund(order_id: str) -> str:
        """Refund an order."""
        effects.append(order_id)
        return "refunded"

    with Runtime(InMemorySessionStore()) as runtime:
        name = "unknown" if failure == "unknown" else "refund"

        _, agent = billing(
            [refund],
            [(name, {"order_id": "7"})],
        )

        if failure == "filter_failure":

            def broken(self, name):
                raise RuntimeError("Injected filter failure")

            monkeypatch.setattr(ToolFilter, "allows", broken)

        session = runtime.sessions().new("failed-filter")
        await execute(runtime, agent, session, PROMPT, streaming)
        result = results(agent, session)[0]

    assert effects == []
    assert result["status"] == "error"

    expected = "not available" if failure == "unknown" else "tool gate failed: RuntimeError"

    assert expected in result["content"][0]["text"]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_configured_gate_allows_structured_validator(
    authorization,
    streaming,
):
    authorization(
        grants=[
            {
                "subjects": ["group:support"],
                "agents": ["billing"],
                "level": "read",
            }
        ]
    )

    with Runtime(InMemorySessionStore()) as runtime:
        module, agent = billing(
            [],
            [("Receipt", {"status": "ok"})],
        )

        module.run_options(
            agent.agent,
            structured_output_model=Receipt,
        )

        session = runtime.sessions().new("structured")
        reply = await execute(
            runtime,
            agent,
            session,
            PROMPT,
            streaming,
        )

        if streaming:
            text = "".join(chunk.delta or "" for chunk in reply)
            assert Receipt.model_validate_json(text).status == "ok"
        else:
            assert isinstance(reply, AgentReplyAny)
            assert reply.content == {"status": "ok"}


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_resume_rechecks_revoked_permission(
    authorization,
    streaming,
):
    configure(authorization, "admin")
    effects = []

    @tool(context=True)
    async def refund(
        order_id: str,
        tool_context: StrandsToolContext,
    ) -> str:
        """Request confirmation before refunding."""
        tool_context.interrupt("confirm", reason=order_id)
        effects.append(order_id)
        return "refunded"

    shown = []

    with Runtime(InMemorySessionStore()) as runtime:
        _, agent = billing(
            [refund],
            [("refund", {"order_id": "7"})],
            shown,
        )

        session = runtime.sessions().new("revoked")

        initial = await execute(
            runtime,
            agent,
            session,
            PROMPT,
            streaming,
        )

        if streaming:
            assert isinstance(initial, list)

            paused = next(chunk.event for chunk in initial if isinstance(chunk.event, RunPaused))
        else:
            assert isinstance(initial, AgentPausedReplyAny)
            paused = initial

        record = PausedRunState.get(session, paused.run_id)

        assert record is not None
        assert effects == []

        # Agent access remains, but refund permission is revoked.
        configure(authorization, "write")

        request = AgentResumeRequestAny(
            run_id=paused.run_id,
            decisions=[
                ResumeDecision(
                    id=record.interruptions[0].id,
                    message="Continue",
                )
            ],
        )

        await execute(
            runtime,
            agent,
            session,
            [request],
            streaming,
        )

        result = results(agent, session)[0]

        assert PausedRunState.get(session, paused.run_id) is None

    assert "refund" in shown[0]
    assert "refund" not in shown[-1]

    assert effects == []
    assert result["status"] == "error"
    assert "requires level admin" in result["content"][0]["text"]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_missing_agent_grant_prevents_model_creation(
    authorization,
    streaming,
):
    authorization(grants=[])
    created = []

    def factory():
        created.append(True)
        return Scripted([])

    with Runtime(InMemorySessionStore()) as runtime:
        module = StrandsModule(
            [
                StrandsAgentSpec(
                    name="billing",
                    model_factory=factory,
                )
            ]
        )

        agent = module.get_agent("billing")
        assert isinstance(agent, StrandsAgent)
        session = runtime.sessions().new("no-grant")

        if streaming:
            chunks = [
                chunk
                async for chunk in runtime.stream(
                    agent,
                    session,
                    PROMPT,
                    principal=ALICE,
                )
            ]

            assert len(chunks) == 1
            assert chunks[0].done is True
            assert chunks[0].error is not None
            assert "not found" in chunks[0].error
            assert chunks[0].event is None
        else:
            with pytest.raises(AgentNotFoundError):
                await execute(
                    runtime,
                    agent,
                    session,
                    PROMPT,
                    False,
                )

    assert created == []


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_another_principal_cannot_reuse_the_session(
    authorization,
    streaming,
):
    configure(authorization, "admin")
    effects = []

    @tool
    def refund(order_id: str) -> str:
        """Refund an order."""
        effects.append(order_id)
        return "refunded"

    bob = Principal(
        subject="bob",
        provider="oidc",
        namespace="https://issuer.example",
        groups=["support"],
    )

    with Runtime(InMemorySessionStore()) as runtime:
        _, agent = billing(
            [refund],
            [("refund", {"order_id": "7"})],
        )

        assert isinstance(agent, StrandsAgent)

        session = runtime.sessions().new("owned-session")

        await execute(
            runtime,
            agent,
            session,
            PROMPT,
            False,
        )

        assert effects == ["7"]

        if streaming:
            chunks = [
                chunk
                async for chunk in runtime.stream(
                    agent,
                    session,
                    PROMPT,
                    principal=bob,
                )
            ]

            assert len(chunks) == 1
            assert chunks[0].done is True
            assert chunks[0].error
            assert chunks[0].event is None
        else:
            with pytest.raises(PermissionError):
                await runtime.run(
                    agent,
                    session,
                    PROMPT,
                    principal=bob,
                )

    assert effects == ["7"]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_visible_tools_are_isolated_between_users(
    authorization,
    streaming,
):
    authorization(
        grants=[
            {
                "subjects": ["user:alice"],
                "agents": ["billing"],
                "level": "admin",
            },
            {
                "subjects": ["user:bob"],
                "agents": ["billing"],
                "level": "write",
            },
        ],
        tools=[
            {
                "agent": "billing",
                "tiers": {"refund": "admin"},
            }
        ],
    )

    effects = []
    shown = []

    @tool
    def refund(order_id: str) -> str:
        """Refund an order."""
        effects.append(order_id)
        return "refunded"

    bob = Principal(
        subject="bob",
        provider="oidc",
        namespace="https://issuer.example",
    )

    with Runtime(InMemorySessionStore()) as runtime:
        _, agent = billing(
            [refund],
            [("refund", {"order_id": "7"})],
            shown,
        )
        assert isinstance(agent, StrandsAgent)

        await execute(
            runtime,
            agent,
            runtime.sessions().new("alice-visible"),
            PROMPT,
            streaming,
        )

        boundary = len(shown)
        session = runtime.sessions().new("bob-hidden")

        if streaming:
            chunks = [
                chunk
                async for chunk in runtime.stream(
                    agent,
                    session,
                    PROMPT,
                    principal=bob,
                )
            ]

            assert chunks[-1].done
            assert not any(chunk.error for chunk in chunks)
        else:
            await runtime.run(
                agent,
                session,
                PROMPT,
                principal=bob,
            )

        assert all("refund" in names for names in shown[:boundary])

        assert shown[boundary:]

        assert all("refund" not in names for names in shown[boundary:])

        assert agent.get_tool_names() == ["refund"]
        assert results(agent, session)[0]["status"] == "error"

    assert effects == ["7"]
