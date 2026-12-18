from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any

from langfuse import Langfuse, propagate_attributes

from ...core import Session
from ...core.event import StreamEvent, TextDelta
from ...core.model import AgentReply, AgentRequest, AgentRequestText, ResumeDecision
from ...core.paused_run import PausedRun
from ...framework.strands.strands import StrandsRunner
from .langfuse import LangFuse


class LangFuseStrandsRunner(StrandsRunner):

    def __init__(self, client: Langfuse | None) -> None:
        """
        Initializes a LangFuseStrandsRunner instance.
        """
        super().__init__()

        if client is None:
            raise RuntimeError("Initialize Langfuse before creating a Strands runner")

        self._client = client

    async def run(
        self,
        agent: Any,
        session: Session,
        requests: list[AgentRequest],
    ) -> AgentReply:
        try:
            with propagate_attributes(session_id=session.id, tags=["agentkernel"]):
                with self._client.start_as_current_observation(
                    name="Agent Kernel Strands",
                    as_type="span",
                ) as span:
                    result = await super().run(agent, session, requests)
                    prompt = result.prompt or "\n".join(request.prompt for request in requests if isinstance(request, AgentRequestText))
                    span.update(input=prompt, output=str(result))
                    return result
        finally:
            LangFuse.flush_on_lambda(self._client)

    async def resume(
        self,
        agent: Any,
        session: Session,
        requests: list[AgentRequest],
        decisions: list[ResumeDecision],
        record: PausedRun,
    ) -> AgentReply:
        try:
            with propagate_attributes(session_id=session.id, tags=["agentkernel"]):
                with self._client.start_as_current_observation(
                    name="Agent Kernel Strands",
                    as_type="span",
                ) as span:
                    result = await super().resume(agent, session, requests, decisions, record)
                    prompt = result.prompt or "\n".join(request.prompt for request in requests if isinstance(request, AgentRequestText))
                    span.update(input=prompt, output=str(result))
                    return result
        finally:
            LangFuse.flush_on_lambda(self._client)

    async def stream(
        self,
        agent: Any,
        session: Session,
        requests: list[AgentRequest],
    ) -> AsyncGenerator[StreamEvent, None]:
        parts: list[str] = []
        prompt = "\n".join(request.prompt for request in requests if isinstance(request, AgentRequestText))

        try:
            with propagate_attributes(session_id=session.id, tags=["agentkernel"]):
                with self._client.start_as_current_observation(
                    name="Agent Kernel Strands",
                    as_type="span",
                ) as span:
                    try:
                        async with aclosing(super().stream(agent, session, requests)) as events:
                            async for event in events:
                                if isinstance(event, TextDelta):
                                    parts.append(event.content)
                                yield event
                    finally:
                        span.update(input=prompt, output="".join(parts))
        finally:
            LangFuse.flush_on_lambda(self._client)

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

        try:
            with propagate_attributes(session_id=session.id, tags=["agentkernel"]):
                with self._client.start_as_current_observation(
                    name="Agent Kernel Strands",
                    as_type="span",
                ) as span:
                    try:
                        async with aclosing(super().resume_stream(agent, session, requests, decisions, record)) as events:
                            async for event in events:
                                if isinstance(event, TextDelta):
                                    parts.append(event.content)
                                yield event
                    finally:
                        span.update(input=prompt, output="".join(parts))
        finally:
            LangFuse.flush_on_lambda(self._client)
