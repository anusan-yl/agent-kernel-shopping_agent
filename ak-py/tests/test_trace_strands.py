"""Test Strands provider wrappers with local telemetry export."""

from importlib import import_module
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import pytest
from langfuse import Langfuse
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from opentelemetry.trace import StatusCode
from strands import Agent, tool
from strands.telemetry.tracer import Tracer
from strands.types.tools import ToolContext as NativeToolContext
from test_strands_runner import (
    FakeResponseModel,
    NoInferenceModel,
    ProductOutput,
    StructuredOutputModel,
)

from agentkernel.core import Runtime, Session
from agentkernel.core.event import RunPaused, TextDelta
from agentkernel.core.model import (
    AgentPausedReplyAny,
    AgentReplyText,
    AgentRequestText,
    ResumeDecision,
)
from agentkernel.core.paused_run import PausedRunState
from agentkernel.framework.strands.strands import StrandsAgent, StrandsRunner
from agentkernel.trace.langfuse.langfuse import LangFuse
from agentkernel.trace.langfuse.strands import LangFuseStrandsRunner


@pytest.fixture
def traced(monkeypatch):
    for key in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(key, raising=False)

    exporter = InMemorySpanExporter()
    provider = TracerProvider(sampler=ALWAYS_ON)
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    native_tracer = Tracer()
    native_tracer.tracer_provider = provider
    native_tracer.tracer = provider.get_tracer("strands.telemetry.tracer")

    monkeypatch.setattr(
        "strands.telemetry.tracer._tracer_instance",
        native_tracer,
    )
    monkeypatch.setattr(
        Runtime,
        "current",
        staticmethod(lambda: Mock()),
    )
    monkeypatch.setattr(
        Runtime,
        "access_gate",
        staticmethod(lambda: None),
    )

    client = Langfuse(
        public_key=f"pk-local-{uuid4().hex}",
        secret_key="local-test-secret",
        tracer_provider=provider,
        span_exporter=InMemorySpanExporter(),
        httpx_client=httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={})),
            trust_env=False,
        ),
    )

    try:
        yield LangFuseStrandsRunner(client), exporter, provider
    finally:
        client.shutdown()
        provider.shutdown()


def make_agent(model_factory, tools=(), options=None):
    agent = Mock(spec=StrandsAgent)
    agent.name = "assistant"
    agent.resolve_run_options = AsyncMock(return_value=options or {})
    agent.create_native_agent.side_effect = lambda: Agent(
        name="assistant",
        model=model_factory(),
        tools=list(tools),
        callback_handler=None,
        session_manager=None,
        background_tasks=False,
    )
    return agent


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("structured", [False, True])
async def test_parent_and_native_session_propagation(
    traced,
    streaming,
    structured,
):
    runner, exporter, _ = traced
    session = Session("parent-test")
    agent = make_agent(
        StructuredOutputModel if structured else FakeResponseModel,
        options={"structured_output_model": ProductOutput} if structured else {},
    )
    requests = [AgentRequestText(prompt="Get product details")]

    if streaming:
        events = [event async for event in runner.stream(agent, session, requests)]
        output = "".join(event.content for event in events if isinstance(event, TextDelta))
    else:
        output = str(await runner.run(agent, session, requests))

    if structured:
        assert "Laptop" in output
    else:
        assert output == "Hello John"

    spans = exporter.get_finished_spans()
    parent = next(span for span in spans if span.name == "Agent Kernel Strands")
    native = next(span for span in spans if span.attributes.get("gen_ai.operation.name") == "invoke_agent")

    assert native.parent.span_id == parent.context.span_id
    assert parent.attributes["session.id"] == session.id
    assert native.attributes["session.id"] == session.id
    assert parent.attributes["langfuse.observation.output"]


@pytest.mark.asyncio
async def test_native_error_is_exported(traced):
    runner, exporter, _ = traced

    await runner.run(
        make_agent(NoInferenceModel),
        Session("error"),
        [AgentRequestText(prompt="Fail")],
    )

    assert any(span.status.status_code == StatusCode.ERROR for span in exporter.get_finished_spans())


@pytest.mark.asyncio
async def test_early_close_ends_parent_before_flush(traced, monkeypatch):
    runner, exporter, _ = traced
    flushed = []

    monkeypatch.setattr(
        LangFuse,
        "flush_on_lambda",
        staticmethod(lambda client: flushed.append(any(span.name == "Agent Kernel Strands" for span in exporter.get_finished_spans()))),
    )

    events = runner.stream(
        make_agent(FakeResponseModel),
        Session("close"),
        [AgentRequestText(prompt="Hello")],
    )

    await anext(events)
    await events.aclose()

    assert flushed == [True]


class ApprovalModel(FakeResponseModel):
    async def stream(self, messages, *args, **kwargs):
        if any("toolResult" in block for block in messages[-1]["content"]):
            async for event in super().stream(messages, *args, **kwargs):
                yield event
            return

        yield {"messageStart": {"role": "assistant"}}
        yield {
            "contentBlockStart": {
                "start": {
                    "toolUse": {
                        "toolUseId": "approve-1",
                        "name": "approval",
                    }
                }
            }
        }
        yield {"contentBlockDelta": {"delta": {"toolUse": {"input": "{}"}}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "tool_use"}}
        yield {
            "metadata": {
                "usage": {
                    "inputTokens": 1,
                    "outputTokens": 1,
                    "totalTokens": 2,
                },
                "metrics": {"latencyMs": 1},
            }
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_pause_resume_parent_and_session(traced, streaming):
    runner, exporter, _ = traced

    @tool(context=True)
    def approval(tool_context: NativeToolContext) -> str:
        """Ask for approval."""
        return tool_context.interrupt("approval", reason="Proceed?")

    agent = make_agent(ApprovalModel, tools=[approval])
    session = Session("hitl")
    requests = [AgentRequestText(prompt="Approve")]

    if streaming:
        events = [event async for event in runner.stream(agent, session, requests)]
        paused = next(event for event in events if isinstance(event, RunPaused))
    else:
        paused = await runner.run(agent, session, requests)
        assert isinstance(paused, AgentPausedReplyAny)

    record = PausedRunState.get(session, paused.run_id)
    assert record is not None

    decisions = [
        ResumeDecision(
            id=record.interruptions[0].id,
            status="approved",
        )
    ]

    if streaming:
        events = [event async for event in runner.resume_stream(agent, session, [], decisions, record)]
        output = "".join(event.content for event in events if isinstance(event, TextDelta))
    else:
        reply = await runner.resume(agent, session, [], decisions, record)
        assert isinstance(reply, AgentReplyText)
        output = reply.response

    assert output == "Hello John"

    spans = exporter.get_finished_spans()
    parents = [span for span in spans if span.name == "Agent Kernel Strands"]
    native = [span for span in spans if span.attributes.get("gen_ai.operation.name") == "invoke_agent"]

    assert len(parents) == len(native) == 2
    assert {span.parent.span_id for span in native} == {span.context.span_id for span in parents}
    assert all(span.attributes["session.id"] == session.id for span in parents + native)
    assert PausedRunState.get(session, record.id) is None


@pytest.mark.parametrize(
    "provider,class_name",
    [
        ("langfuse", "LangFuse"),
        ("logfire", "Logfire"),
        ("openllmetry", "OpenLLMetry"),
        ("cloudwatch", "CloudWatch"),
    ],
)
def test_provider_factory(provider, class_name):
    provider_class = getattr(
        import_module(f"agentkernel.trace.{provider}.{provider}"),
        class_name,
    )
    instance = provider_class()

    if provider == "langfuse":
        instance._client = Mock()

    runner = instance.strands()

    assert isinstance(runner, StrandsRunner)
    assert type(runner).__name__ == f"{class_name}StrandsRunner"


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["logfire", "openllmetry", "cloudwatch"])
async def test_other_provider_parent(traced, monkeypatch, provider):
    _, exporter, local_provider = traced

    from opentelemetry import trace as trace_api

    monkeypatch.setattr(
        trace_api,
        "get_tracer",
        local_provider.get_tracer,
    )

    if provider == "logfire":
        import logfire

        from agentkernel.trace.logfire.logfire import Logfire
        from agentkernel.trace.logfire.strands import LogfireStrandsRunner

        local_logfire = logfire.configure(
            local=True,
            metrics=False,
            send_to_logfire=False,
            console=False,
            sampling=logfire.SamplingOptions(head=ALWAYS_ON),
            scrubbing=logfire.ScrubbingOptions(callback=Logfire._keep_session_id),
            additional_span_processors=[SimpleSpanProcessor(exporter)],
        )
        monkeypatch.setattr(
            "agentkernel.trace.logfire.strands.logfire",
            local_logfire,
        )
        runner = LogfireStrandsRunner()
        session_key = "session_id"

    elif provider == "openllmetry":
        from agentkernel.trace.openllmetry.strands import (
            OpenLLMetryStrandsRunner,
        )

        runner = OpenLLMetryStrandsRunner()
        session_key = "session_id"

    else:
        from agentkernel.trace.cloudwatch.cloudwatch import (
            CloudWatch,
            SessionSpanProcessor,
        )
        from agentkernel.trace.cloudwatch.strands import CloudWatchStrandsRunner

        local_provider.add_span_processor(SessionSpanProcessor())
        runner = CloudWatchStrandsRunner(CloudWatch())
        session_key = "session.id"

    reply = await runner.run(
        make_agent(FakeResponseModel),
        Session("other-provider"),
        [AgentRequestText(prompt="Hello")],
    )

    assert isinstance(reply, AgentReplyText)
    assert reply.response == "Hello John"

    spans = exporter.get_finished_spans()
    parent = next(span for span in spans if span.name == "Agent Kernel Strands")
    native = next(span for span in spans if span.attributes.get("gen_ai.operation.name") == "invoke_agent")

    assert native.parent.span_id == parent.context.span_id
    assert parent.attributes[session_key] == "other-provider"
