from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any

from ...core import Agent, Session
from ...core.event import StreamEvent, TextDelta
from ...core.model import AgentReply, AgentRequest, AgentRequestText, ResumeDecision
from ...core.paused_run import PausedRun
from ...framework.strands.strands import StrandsRealtimeRunner, StrandsRunner
from ..base import RealtimeCallSpan, TracedRealtimeRunner
from .cloudwatch import INPUT_VALUE, OUTPUT_VALUE, CloudWatch, CloudWatchRealtimeCallSpan


class CloudWatchStrandsRunner(StrandsRunner):

    def __init__(self, tracer: CloudWatch) -> None:
        """
        Initializes a CloudWatchStrandsRunner instance.
        """
        super().__init__()
        self._tracer = tracer

    async def run(
        self,
        agent: Any,
        session: Session,
        requests: list[AgentRequest],
    ) -> AgentReply:
        with self._tracer.span("Agent Kernel Strands", session) as span:
            result = await super().run(agent, session, requests)
            prompt = result.prompt or "\n".join(request.prompt for request in requests if isinstance(request, AgentRequestText))
            span.set_attribute(INPUT_VALUE, prompt)
            span.set_attribute(OUTPUT_VALUE, str(result))
            return result

    async def resume(
        self,
        agent: Any,
        session: Session,
        requests: list[AgentRequest],
        decisions: list[ResumeDecision],
        record: PausedRun,
    ) -> AgentReply:
        with self._tracer.span("Agent Kernel Strands", session) as span:
            result = await super().resume(agent, session, requests, decisions, record)
            prompt = result.prompt or "\n".join(request.prompt for request in requests if isinstance(request, AgentRequestText))
            span.set_attribute(INPUT_VALUE, prompt)
            span.set_attribute(OUTPUT_VALUE, str(result))
            return result

    async def stream(
        self,
        agent: Any,
        session: Session,
        requests: list[AgentRequest],
    ) -> AsyncGenerator[StreamEvent, None]:
        parts: list[str] = []
        prompt = "\n".join(request.prompt for request in requests if isinstance(request, AgentRequestText))

        with self._tracer.span("Agent Kernel Strands", session) as span:
            try:
                async with aclosing(super().stream(agent, session, requests)) as events:
                    async for event in events:
                        if isinstance(event, TextDelta):
                            parts.append(event.content)
                        yield event
            finally:
                span.set_attribute(INPUT_VALUE, prompt)
                span.set_attribute(OUTPUT_VALUE, "".join(parts))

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

        with self._tracer.span("Agent Kernel Strands", session) as span:
            try:
                async with aclosing(super().resume_stream(agent, session, requests, decisions, record)) as events:
                    async for event in events:
                        if isinstance(event, TextDelta):
                            parts.append(event.content)
                        yield event
            finally:
                span.set_attribute(INPUT_VALUE, prompt)
                span.set_attribute(OUTPUT_VALUE, "".join(parts))


class CloudWatchStrandsRealtimeRunner(TracedRealtimeRunner, StrandsRealtimeRunner):
    """
    The Strands realtime runner with one CloudWatch span over each call, tagged with the session id as this provider's ``run()`` span is.
    """

    SPAN_NAME = "Agent Kernel Strands realtime"

    def _start_call_span(self, session: Session, agent: Agent) -> RealtimeCallSpan:
        return CloudWatchRealtimeCallSpan(self.SPAN_NAME, session.id)
