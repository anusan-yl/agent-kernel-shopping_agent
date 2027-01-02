from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any

import logfire
from opentelemetry import trace

from ...core import Agent, Session
from ...core.event import StreamEvent, TextDelta
from ...core.model import AgentReply, AgentRequest, AgentRequestText, ResumeDecision
from ...core.paused_run import PausedRun
from ...framework.strands.strands import StrandsRealtimeRunner, StrandsRunner
from ..base import RealtimeCallSpan, TracedRealtimeRunner
from ..otel import OTelRealtimeCallSpan


class LogfireStrandsRunner(StrandsRunner):

    async def run(
        self,
        agent: Any,
        session: Session,
        requests: list[AgentRequest],
    ) -> AgentReply:
        with logfire.span("Agent Kernel Strands", session_id=session.id) as span:
            result = await super().run(agent, session, requests)
            prompt = result.prompt or "\n".join(request.prompt for request in requests if isinstance(request, AgentRequestText))
            span.set_attribute("input", prompt)
            span.set_attribute("output", str(result))
            return result

    async def resume(
        self,
        agent: Any,
        session: Session,
        requests: list[AgentRequest],
        decisions: list[ResumeDecision],
        record: PausedRun,
    ) -> AgentReply:
        with logfire.span("Agent Kernel Strands", session_id=session.id) as span:
            result = await super().resume(agent, session, requests, decisions, record)
            prompt = result.prompt or "\n".join(request.prompt for request in requests if isinstance(request, AgentRequestText))
            span.set_attribute("input", prompt)
            span.set_attribute("output", str(result))
            return result

    async def stream(
        self,
        agent: Any,
        session: Session,
        requests: list[AgentRequest],
    ) -> AsyncGenerator[StreamEvent, None]:
        parts: list[str] = []
        prompt = "\n".join(request.prompt for request in requests if isinstance(request, AgentRequestText))

        with logfire.span("Agent Kernel Strands", session_id=session.id) as span:
            try:
                async with aclosing(super().stream(agent, session, requests)) as events:
                    async for event in events:
                        if isinstance(event, TextDelta):
                            parts.append(event.content)
                        yield event
            finally:
                span.set_attribute("input", prompt)
                span.set_attribute("output", "".join(parts))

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

        with logfire.span("Agent Kernel Strands", session_id=session.id) as span:
            try:
                async with aclosing(super().resume_stream(agent, session, requests, decisions, record)) as events:
                    async for event in events:
                        if isinstance(event, TextDelta):
                            parts.append(event.content)
                        yield event
            finally:
                span.set_attribute("input", prompt)
                span.set_attribute("output", "".join(parts))


class LogfireStrandsRealtimeRunner(TracedRealtimeRunner, StrandsRealtimeRunner):
    """
    The Strands realtime runner with one Logfire span over each call, tagged with the session id as this provider's ``run()`` span is.
    """

    SPAN_NAME = "Agent Kernel Strands realtime"

    def _start_call_span(self, session: Session, agent: Agent) -> RealtimeCallSpan:
        return OTelRealtimeCallSpan(trace.get_tracer("agentkernel.trace.logfire"), self.SPAN_NAME, {"session_id": session.id})
