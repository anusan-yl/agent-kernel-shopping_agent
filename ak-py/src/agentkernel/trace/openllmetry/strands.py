from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any

from opentelemetry import context as context_api
from opentelemetry import trace as trace_api
from opentelemetry.semconv_ai import SpanAttributes
from traceloop.sdk.config import is_content_tracing_enabled

from ...core import Agent, Session
from ...core.event import StreamEvent, TextDelta
from ...core.model import AgentReply, AgentRequest, AgentRequestText, ResumeDecision
from ...core.paused_run import PausedRun
from ...framework.strands.strands import StrandsRealtimeRunner, StrandsRunner
from ..base import RealtimeCallSpan, TracedRealtimeRunner
from .openllmetry import OpenLLMetryRealtimeCallSpan, TraceloopContext


class OpenLLMetryStrandsRunner(StrandsRunner):

    async def run(
        self,
        agent: Any,
        session: Session,
        requests: list[AgentRequest],
    ) -> AgentReply:
        with TraceloopContext(
            app_name="AgentKernel Strands",
            association_properties={"session_id": session.id},
        ):
            with trace_api.get_tracer("agentkernel.strands").start_as_current_span(
                "Agent Kernel Strands",
                attributes={"session_id": session.id},
            ) as span:
                result = await super().run(agent, session, requests)

                if is_content_tracing_enabled() or bool(context_api.get_value("override_enable_content_tracing")):
                    prompt = result.prompt or "\n".join(request.prompt for request in requests if isinstance(request, AgentRequestText))
                    span.set_attribute(SpanAttributes.TRACELOOP_ENTITY_INPUT, prompt)
                    span.set_attribute(SpanAttributes.TRACELOOP_ENTITY_OUTPUT, str(result))

                return result

    async def resume(
        self,
        agent: Any,
        session: Session,
        requests: list[AgentRequest],
        decisions: list[ResumeDecision],
        record: PausedRun,
    ) -> AgentReply:
        with TraceloopContext(
            app_name="AgentKernel Strands",
            association_properties={"session_id": session.id},
        ):
            with trace_api.get_tracer("agentkernel.strands").start_as_current_span(
                "Agent Kernel Strands",
                attributes={"session_id": session.id},
            ) as span:
                result = await super().resume(agent, session, requests, decisions, record)

                if is_content_tracing_enabled() or bool(context_api.get_value("override_enable_content_tracing")):
                    prompt = result.prompt or "\n".join(request.prompt for request in requests if isinstance(request, AgentRequestText))
                    span.set_attribute(SpanAttributes.TRACELOOP_ENTITY_INPUT, prompt)
                    span.set_attribute(SpanAttributes.TRACELOOP_ENTITY_OUTPUT, str(result))

                return result

    async def stream(
        self,
        agent: Any,
        session: Session,
        requests: list[AgentRequest],
    ) -> AsyncGenerator[StreamEvent, None]:
        parts: list[str] = []
        prompt = "\n".join(request.prompt for request in requests if isinstance(request, AgentRequestText))

        with TraceloopContext(
            app_name="AgentKernel Strands",
            association_properties={"session_id": session.id},
        ):
            with trace_api.get_tracer("agentkernel.strands").start_as_current_span(
                "Agent Kernel Strands",
                attributes={"session_id": session.id},
            ) as span:
                try:
                    async with aclosing(super().stream(agent, session, requests)) as events:
                        async for event in events:
                            if isinstance(event, TextDelta):
                                parts.append(event.content)
                            yield event
                finally:
                    if is_content_tracing_enabled() or bool(context_api.get_value("override_enable_content_tracing")):
                        span.set_attribute(SpanAttributes.TRACELOOP_ENTITY_INPUT, prompt)
                        span.set_attribute(SpanAttributes.TRACELOOP_ENTITY_OUTPUT, "".join(parts))

    async def resume_stream(
        self,
        agent: Any,
        session: Session,
        requests: list[AgentRequest],
        decisions: list[ResumeDecision],
        record: PausedRun,
    ) -> AsyncGenerator[StreamEvent, None]:
        parts: list[str] = []
        prompt = "\n".join(request.prompt for request in requests if isinstance(request, AgentRequestText))

        with TraceloopContext(
            app_name="AgentKernel Strands",
            association_properties={"session_id": session.id},
        ):
            with trace_api.get_tracer("agentkernel.strands").start_as_current_span(
                "Agent Kernel Strands",
                attributes={"session_id": session.id},
            ) as span:
                try:
                    async with aclosing(super().resume_stream(agent, session, requests, decisions, record)) as events:
                        async for event in events:
                            if isinstance(event, TextDelta):
                                parts.append(event.content)
                            yield event
                finally:
                    if is_content_tracing_enabled() or bool(context_api.get_value("override_enable_content_tracing")):
                        span.set_attribute(SpanAttributes.TRACELOOP_ENTITY_INPUT, prompt)
                        span.set_attribute(SpanAttributes.TRACELOOP_ENTITY_OUTPUT, "".join(parts))


class OpenLLMetryStrandsRealtimeRunner(TracedRealtimeRunner, StrandsRealtimeRunner):
    """
    The Strands realtime runner with one OpenLLMetry span over each call, tagged with the session id as this provider's ``run()`` span is.
    """

    SPAN_NAME = "Agent Kernel Strands realtime"

    def _start_call_span(self, session: Session, agent: Agent) -> RealtimeCallSpan:
        return OpenLLMetryRealtimeCallSpan(self.SPAN_NAME, session.id)
