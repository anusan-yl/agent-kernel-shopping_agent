from __future__ import annotations

import base64
import binascii
import logging
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import aclosing
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any, cast
from uuid import uuid4

from strands import Agent, tool
from strands.hooks import BeforeToolCallEvent, HookOrder
from strands.middleware import InvokeModelContext, InvokeModelStage
from strands.models.model import Model
from strands.types import Snapshot
from strands.types.content import ContentBlock
from strands.types.interrupt import InterruptResponseContent

from ...core import Agent as BaseAgent
from ...core import Runner as BaseRunner
from ...core import Runtime, Session, ToolBuilder, ToolContext, ToolGate
from ...core.config import AKConfig
from ...core.event import (
    MessageEnd,
    MessageStart,
    PausedInterruption,
    RunPaused,
    StreamEvent,
    TextDelta,
)
from ...core.model import (
    AgentPausedReplyAny,
    AgentReply,
    AgentReplyAny,
    AgentReplyText,
    AgentRequest,
    AgentRequestAny,
    AgentRequestFile,
    AgentRequestImage,
    AgentRequestText,
    AgentResumeRequestAny,
    ResumeDecision,
)
from ...core.module import Module
from ...core.paused_run import (
    PausedRun,
    PausedRunState,
)
from ...core.util.error_util import user_facing_error_message
from ...trace import Trace

FRAMEWORK = "strands"

_SUPPORTED_RUN_OPTIONS = {
    "invocation_state",
    "idempotency_token",
    "invocation_context",
    "structured_output_model",
    "structured_output_prompt",
}

_log = logging.getLogger("ak.strands.runner")

_RESERVED_INVOCATION_STATE_KEYS = {
    "data",
    "delta",
    "current_tool_use",
    "message",
    "result",
    "event",
    "type",
    "reasoningText",
    "citation",
}


def _validate_supported_run_options(options: Mapping[str, Any]) -> None:
    """Reject native options that the adapter does not support."""
    unsupported = set(options) - _SUPPORTED_RUN_OPTIONS

    if unsupported:
        raise ValueError(
            f"Unsupported Strands run options: {', '.join(sorted(unsupported))}. " "Pass custom application data through invocation_state."
        )


def _validate_invocation_state(value: Any) -> None:
    """Prevent application state from overwriting native stream fields."""
    if value is None:
        return

    if not isinstance(value, dict):
        raise TypeError("invocation_state must be a dictionary")

    collisions = _RESERVED_INVOCATION_STATE_KEYS.intersection(value)

    if collisions:
        raise ValueError(
            "Reserved Strands invocation_state keys: " f"{', '.join(sorted(collisions))}. " "Put application data under a separate key such as 'app'."
        )


class StrandsToolBuilder(ToolBuilder):
    """
    Tool builder for Strands Agents SDK.

    Wraps generic tool functions into native Strands tools
    using the SDK's tool decorator.
    """

    @classmethod
    def bind(cls, funcs: list[Callable], **options: Any) -> list[Any]:
        """
        Bind generic Python functions to Strands tool definitions.

        :param funcs: List of callable tool functions.
        :param options: Keyword arguments passed to the native tool decorator.
        :return: List of Strands-compatible tools.
        :raises TypeError: If a function is not callable or an option is unsupported.
        """
        if "needs_approval" in options:
            raise TypeError("Strands tool approval is not supported yet")

        tools = []

        for func in funcs:
            if not callable(func):
                raise TypeError(f"Expected a callable, got {type(func).__name__}")

            tools.append(tool(func, **options))

        return tools


@dataclass
class StrandsAgentSpec:
    """
    Declares reusable configuration for a Strands agent.

    A fresh native Agent is created from this specification
    for each request.
    """

    name: str
    model_factory: Callable[[], Model]
    description: str = ""
    system_prompt: str | None = None
    tools: list[Any] = field(default_factory=list)


class StrandsSession:
    """
    Stores native Strands agent snapshots within an
    Agent Kernel session.

    Each agent maintains its own snapshot.
    """

    def __init__(self) -> None:
        self._snapshots: dict[str, dict[str, Any]] = {}

    def restore(self, agent_name: str, agent: Agent) -> None:
        """
        Restore the previously saved state for an agent.

        :param agent_name: Agent Kernel agent name.
        :param agent: Native Strands agent to restore.
        """
        stored = self._snapshots.get(agent_name)

        if stored is None:
            return

        snapshot = Snapshot.from_dict(deepcopy(stored))

        agent.load_snapshot(snapshot)

    def save(self, agent_name: str, agent: Agent) -> None:
        """
        Capture and store the current native agent state.

        :param agent_name: Agent Kernel agent name.
        :param agent: Native Strands agent.
        """
        snapshot = agent.take_snapshot(preset="session")

        self._snapshots[agent_name] = deepcopy(snapshot.to_dict())


class StrandsRunner(BaseRunner):
    def __init__(self) -> None:
        super().__init__(FRAMEWORK)

    @staticmethod
    def _session(session: Session | None) -> StrandsSession | None:
        """Return the Strands session associated with the AK session."""

        if session is None:
            return None

        stored = session.get(FRAMEWORK)

        if stored is None:
            stored = StrandsSession()
            session.set(FRAMEWORK, stored)

        if not isinstance(stored, StrandsSession):
            raise TypeError("Expected StrandsSession in AK session")

        return stored

    def _prepare_session(
        self,
        agent: StrandsAgent,
        session: Session | None,
    ) -> tuple[Agent, StrandsSession | None]:
        """
        Create a native agent and restore its previous session state.

        :param agent: Agent Kernel Strands agent.
        :param session: Agent Kernel session, or None for a stateless run.
        :return: Native Strands agent and associated Strands session.
        """
        native_agent = agent.create_native_agent()

        strands_session = self._session(session)

        if strands_session is not None:
            strands_session.restore(agent.name, native_agent)

        return native_agent, strands_session

    @staticmethod
    def _finalize_session(
        agent_name: str,
        strands_session: StrandsSession | None,
        native_agent: Agent,
    ) -> None:
        """
        Capture the native agent state after successful execution.

        :param agent_name: Agent Kernel agent name.
        :param strands_session: Associated Strands session.
        :param native_agent: Native Strands agent after execution.
        """
        if strands_session is None:
            return

        strands_session.save(agent_name, native_agent)

    @staticmethod
    def _decode_attachment(
        data: str,
        mime_type: str | None,
    ) -> tuple[str, bytes]:
        """Decode a base64 attachment and resolve its MIME type."""
        if not data:
            raise ValueError("Attachment data is empty")

        if data.lower().startswith(("http://", "https://", "s3://")):
            raise ValueError("Strands attachments require base64 data; URLs are unsupported")

        if data.startswith("data:"):
            header, separator, data = data.partition(",")
            if not separator or not header.lower().endswith(";base64"):
                raise ValueError("Attachment must use a base64 data URI")

            embedded_mime = header[5:].split(";", 1)[0].strip().lower()
            if not embedded_mime:
                raise ValueError("Attachment data URI is missing its MIME type")

            if mime_type and mime_type.strip().lower() != embedded_mime:
                raise ValueError("Attachment MIME types do not match")

            mime_type = embedded_mime

        if not mime_type:
            raise ValueError("Attachment mime_type is required")

        try:
            raw = base64.b64decode(data, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("Attachment contains invalid base64 data") from exc

        if not raw:
            raise ValueError("Attachment data is empty")

        return mime_type.strip().lower(), raw

    @staticmethod
    def _process_requests(
        requests: list[AgentRequest],
    ) -> tuple[str, list[ContentBlock]]:
        """Convert AK requests into native Strands content."""
        image_formats = {
            "image/png": "png",
            "image/jpeg": "jpeg",
            "image/gif": "gif",
            "image/webp": "webp",
        }
        document_formats = {
            "application/pdf": "pdf",
            "text/csv": "csv",
            "application/msword": "doc",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
            "application/vnd.ms-excel": "xls",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
            "text/html": "html",
            "text/plain": "txt",
            "text/markdown": "md",
        }

        prompts: list[str] = []
        content: list[ContentBlock] = []
        document_count = 0

        for req in requests:
            if isinstance(req, AgentRequestAny):
                continue

            if isinstance(req, AgentRequestText):
                prompts.append(req.prompt)
                content.append({"text": req.prompt})

            elif isinstance(req, AgentRequestImage):
                mime, raw = StrandsRunner._decode_attachment(req.image_data, req.mime_type)
                if mime not in image_formats:
                    raise ValueError(f"Unsupported image MIME type: {mime}")

                if req.prompt:
                    prompts.append(req.prompt)
                    content.append({"text": req.prompt})

                content.append(
                    cast(
                        ContentBlock,
                        {
                            "image": {
                                "format": image_formats[mime],
                                "source": {"bytes": raw},
                            }
                        },
                    )
                )

            elif isinstance(req, AgentRequestFile):
                mime, raw = StrandsRunner._decode_attachment(req.file_data, req.mime_type)
                if mime not in document_formats:
                    raise ValueError(f"Unsupported document MIME type: {mime}")

                document_count += 1
                content.append(
                    cast(
                        ContentBlock,
                        {
                            "document": {
                                "format": document_formats[mime],
                                "name": f"Document {document_count}",
                                "source": {"bytes": raw},
                            }
                        },
                    )
                )

            else:
                raise ValueError(f"Unsupported request type: {type(req).__name__}")

        return "\n".join(prompts), content

    def _paused_reply(
        self,
        agent: StrandsAgent,
        session: Session | None,
        native_agent: Agent,
        result: Any,
        incoming: dict[str, Any] | None,
        produced: dict[str, Any] | None,
        previous_record: PausedRun | None = None,
    ) -> AgentPausedReplyAny:
        """
        Capture an interrupted Strands execution and
        register it as an Agent Kernel paused run.
        """

        if session is None:
            raise ValueError("Strands HITL requires a session")

        if not result.interrupts:
            raise RuntimeError("Strands interrupted without interruptions")

        interruptions = [
            PausedInterruption(
                id=item.id,
                kind="input_required",
                message=(item.reason if isinstance(item.reason, str) else item.name),
                payload=item.reason,
            )
            for item in result.interrupts
        ]

        snapshot = native_agent.take_snapshot(preset="session")
        payload = deepcopy(snapshot.to_dict())

        # Partial resume can return interruptions with their original IDs.
        # Clear only the superseded run to preserve other agents' pauses.
        if previous_record is not None:
            PausedRunState.clear(session, previous_record.id)

        record = PausedRunState.add(
            session,
            agent=agent.name,
            runner=self.name,
            interruptions=interruptions,
            payload=payload,
        )

        try:
            self._store_framework_context(session, incoming, produced)
        except Exception:
            _log.exception(
                "Session '%s': framework context write-back failed " "while saving a paused Strands run",
                session.id,
            )
        return AgentPausedReplyAny(
            run_id=record.id,
            session_id=session.id,
            agent=agent.name,
            interruptions=record.interruptions,
        )

    def _restore(
        self,
        agent: StrandsAgent,
        record: PausedRun,
    ) -> Agent:
        """
        Create a fresh native agent and restore the
        interrupted execution from its paused snapshot.
        """

        if record.agent != agent.name:
            raise ValueError("Paused run belongs to another agent")

        if record.runner != self.name:
            raise ValueError("Paused run belongs to another runner")

        try:
            native_agent = agent.create_native_agent()

            snapshot = Snapshot.from_dict(deepcopy(record.payload))

            native_agent.load_snapshot(snapshot)

            return native_agent

        except Exception as e:
            raise ValueError(f"Cannot restore paused Strands run " f"'{record.id}': {e}") from e

    @staticmethod
    def _apply(
        decisions: list[ResumeDecision],
    ) -> list[InterruptResponseContent]:
        """
        Convert Agent Kernel resume decisions into
        native Strands interrupt responses.
        """

        content: list[InterruptResponseContent] = []
        response: Any
        for decision in decisions:
            if decision.status is not None:
                if decision.payload is not None:
                    raise ValueError("Cannot combine status and payload")
                response = decision.status

            elif decision.payload is not None:
                response = decision.payload

            elif decision.message is not None:
                response = decision.message

            else:
                raise ValueError(f"No response for interrupt '{decision.id}'")

            content.append(
                {
                    "interruptResponse": {
                        "interruptId": decision.id,
                        "response": response,
                    }
                }
            )

        return content

    def _ensure_no_pending_run(
        self,
        agent: StrandsAgent,
        session: Session | None,
    ) -> None:
        """Prevent new execution while the agent has a pending pause."""

        if session is None:
            return

        for record in PausedRunState.list(session):
            if record.agent == agent.name and record.runner == self.name:
                raise ValueError(f"Agent '{agent.name}' has a pending " f"paused run '{record.id}'. " "Resume it before starting a new execution.")

    @property
    def supports_pause(self) -> bool:
        """Indicate that the runner supports pause and resume."""
        return True

    def _native_run_kwargs(
        self,
        options: dict[str, Any],
        framework_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build native Strands invocation arguments."""

        kwargs = self._native_kwargs(options)

        _validate_supported_run_options(kwargs)

        invocation_state = kwargs.get("invocation_state")
        _validate_invocation_state(invocation_state)

        if invocation_state is not None:
            # Strands mutates invocation_state during execution.
            invocation_state = deepcopy(invocation_state)

            # Framework context is owned by Agent Kernel.
            invocation_state.pop("framework_context", None)

        if framework_context is not None:
            if invocation_state is None:
                invocation_state = {}

            invocation_state["framework_context"] = framework_context

        if invocation_state is not None:
            kwargs["invocation_state"] = invocation_state

        return kwargs

    @staticmethod
    def _install_tool_gate(
        native_agent: Agent,
        session: Session | None,
        options: Mapping[str, Any],
    ) -> None:
        """Filter model-visible tools and enforce execution permissions."""
        if session is None or ToolGate.current(session) is None:
            return

        structured_model = options.get("structured_output_model")

        def is_output_validator(name: str) -> bool:
            selected = native_agent.tool_registry.dynamic_tools.get(name)

            return (
                structured_model is not None
                and selected is not None
                and selected.tool_name == name
                and selected.tool_type == "structured_output"
                and getattr(
                    selected,
                    "structured_output_model",
                    None,
                )
                is structured_model
            )

        def filter_tools(
            context: InvokeModelContext,
        ) -> InvokeModelContext:
            visible = [spec for spec in context.tool_specs if (is_output_validator(spec["name"]) or ToolGate.refusal(spec["name"], session) is None)]

            return context.replace(tool_specs=visible)

        native_agent.add_middleware(
            InvokeModelStage.Input,
            filter_tools,
        )

        def before_tool_call(event: BeforeToolCallEvent) -> None:
            name = event.tool_use["name"]
            selected = event.selected_tool

            if is_output_validator(name) and native_agent.tool_registry.dynamic_tools.get(name) is selected:
                return

            reason = ToolGate.refusal(name, session)

            if reason is None and selected is not None and selected.tool_name != name:
                reason = ToolGate.refusal(
                    selected.tool_name,
                    session,
                )

            if reason is not None:
                event.cancel_tool = reason

        native_agent.add_hook(
            before_tool_call,
            BeforeToolCallEvent,
            order=HookOrder.SDK_LAST,
        )

    @staticmethod
    def _validate_completed_result(
        result: Any,
        structured_mode: bool = False,
    ) -> None:
        """Validate completion before committing conversation state."""
        completed = result.stop_reason in ("end_turn", "stop_sequence")
        structured_completion = result.stop_reason == "tool_use" and result.structured_output is not None

        if not completed and not structured_completion:
            raise RuntimeError(f"Strands execution stopped: {result.stop_reason}")

        if structured_mode and result.structured_output is None:
            raise RuntimeError("Strands completed without the requested structured output")

    async def run(
        self,
        agent: StrandsAgent,
        session: Session,
        requests: list[AgentRequest],
    ) -> AgentReply:
        """Execute a Strands agent and persist its session state."""

        prompt = ""
        context: ToolContext | None = None

        try:

            self._ensure_no_pending_run(agent, session)

            # Establish AK tool execution context.
            context = ToolContext(
                Runtime.current(),
                agent,
                session,
                requests,
            ).set()

            # Convert AK requests.
            prompt, content = self._process_requests(requests)

            if not content:
                return AgentReplyText(response="Sorry. No valid content found in the requests")

            # Resolve per-run options.
            options = await agent.resolve_run_options(session, requests)

            # Prepare framework context.
            incoming = self._load_framework_context(session)
            produced = deepcopy(incoming)

            context.framework_context = produced

            # Create agent and restore previous snapshot.
            native_agent, strands_session = self._prepare_session(agent, session)

            kwargs = self._native_run_kwargs(options, produced)
            self._install_tool_gate(native_agent, session, options)

            result = await native_agent.invoke_async(
                content,
                **kwargs,
            )

            if result.stop_reason == "interrupt":
                return self._paused_reply(
                    agent,
                    session,
                    native_agent,
                    result,
                    incoming,
                    produced,
                )

            # Validate completed execution.
            self._validate_completed_result(
                result,
                structured_mode=options.get("structured_output_model") is not None,
            )

            # Capture the completed conversation.
            self._finalize_session(
                agent.name,
                strands_session,
                native_agent,
            )

            # Persist framework context separately.
            try:
                self._store_framework_context(session, incoming, produced)
            except Exception:
                _log.exception(
                    "Session '%s': framework context write-back failed",
                    session.id if session is not None else None,
                )

            structured = AgentReplyAny.from_output(
                result.structured_output,
                prompt,
            )

            if structured is not None:
                return structured

            return AgentReplyText(
                response=str(result).rstrip("\n"),
                prompt=prompt,
            )

        except Exception as e:
            _log.exception("Strands execution failed")
            return AgentReplyText(
                response=user_facing_error_message(e),
                prompt=prompt,
            )

        finally:
            if context is not None:
                context.reset()

    async def resume(
        self,
        agent: StrandsAgent,
        session: Session,
        requests: list[AgentRequest],
        decisions: list[ResumeDecision],
        record: PausedRun,
    ) -> AgentReply:
        """
        Resume a previously interrupted Strands execution.
        """

        if session is None:
            raise ValueError("Strands HITL requires a session")

        self._reject_unresumable(requests)

        # Validate and convert human decisions.
        content = self._apply(decisions)

        # Restore the interrupted native agent.
        native_agent = self._restore(agent, record)

        context: ToolContext | None = None

        try:
            # Establish AK tool execution context.
            context = ToolContext(
                Runtime.current(),
                agent,
                session,
                requests,
            ).set()

            # Resolve per-run options.
            options = await agent.resolve_run_options(
                session,
                requests,
            )

            # Restore framework context.
            incoming = self._load_framework_context(session)

            produced = deepcopy(incoming)

            context.framework_context = produced

            # Get the normal Strands session.
            strands_session = self._session(session)

            kwargs = self._native_run_kwargs(options, produced)
            self._install_tool_gate(native_agent, session, options)

            result = await native_agent.invoke_async(
                content,
                **kwargs,
            )
            # Execution may require another human decision.
            if result.stop_reason == "interrupt":
                return self._paused_reply(
                    agent,
                    session,
                    native_agent,
                    result,
                    incoming,
                    produced,
                    previous_record=record,
                )

            # Validate completed execution.
            self._validate_completed_result(
                result,
                structured_mode=options.get("structured_output_model") is not None,
            )

            # Save the completed conversation.
            self._finalize_session(
                agent.name,
                strands_session,
                native_agent,
            )

            # Clear the completed pause before context write-back
            # to prevent replay if context persistence fails.
            PausedRunState.clear(
                session,
                record.id,
            )

            # Save framework context changes.
            try:
                self._store_framework_context(session, incoming, produced)
            except Exception:
                _log.exception(
                    "Session '%s': framework context write-back failed",
                    session.id if session is not None else None,
                )

            structured = AgentReplyAny.from_output(
                result.structured_output,
            )

            if structured is not None:
                return structured

            return AgentReplyText(
                response=str(result).rstrip("\n"),
            )

        except Exception as e:
            _log.exception(
                "Strands resume failed for paused run '%s'",
                record.id,
            )
            return AgentReplyText(
                response=user_facing_error_message(e),
            )

        finally:
            if context is not None:
                context.reset()

    async def stream(
        self,
        agent: StrandsAgent,
        session: Session,
        requests: list[AgentRequest],
    ) -> AsyncGenerator[StreamEvent, None]:
        """Stream a new Strands execution."""

        self._ensure_no_pending_run(agent, session)

        _, content = self._process_requests(requests)

        if not content:
            return

        native_agent, strands_session = self._prepare_session(agent, session)

        events = self._stream_native(
            agent=agent,
            session=session,
            requests=requests,
            content=content,
            native_agent=native_agent,
            strands_session=strands_session,
        )

        async with aclosing(events):
            async for event in events:
                yield event

    async def resume_stream(
        self,
        agent: StrandsAgent,
        session: Session,
        requests: list[AgentRequest],
        decisions: list[ResumeDecision],
        record: PausedRun,
    ) -> AsyncGenerator[StreamEvent, None]:
        """Resume and stream an interrupted Strands execution."""

        if session is None:
            raise ValueError("Strands HITL requires a session")

        self._reject_unresumable(requests)

        content = self._apply(decisions)

        native_agent = self._restore(agent, record)

        strands_session = self._session(session)

        events = self._stream_native(
            agent=agent,
            session=session,
            requests=requests,
            content=content,
            native_agent=native_agent,
            strands_session=strands_session,
            record=record,
        )

        async with aclosing(events):
            async for event in events:
                yield event

    @staticmethod
    def _reject_unresumable(
        requests: list[AgentRequest],
    ) -> None:
        """Reject new prompts submitted alongside a resume request."""

        for request in requests:
            if isinstance(request, (AgentRequestAny, AgentResumeRequestAny)):
                continue

            if isinstance(request, AgentRequestText) and not request.prompt:
                continue

            raise ValueError("Strands cannot accept new content " "alongside an interrupt response. " "Send a separate request after resuming.")

    async def _stream_native(
        self,
        agent: StrandsAgent,
        session: Session,
        requests: list[AgentRequest],
        content: list[ContentBlock] | list[InterruptResponseContent],
        native_agent: Agent,
        strands_session: StrandsSession | None,
        record: PausedRun | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        """Execute and stream a new or resumed Strands run."""

        context: ToolContext | None = None

        try:
            context = ToolContext(
                Runtime.current(),
                agent,
                session,
                requests,
            ).set()

            options = await agent.resolve_run_options(session, requests)

            structured_mode = options.get("structured_output_model") is not None

            incoming = self._load_framework_context(session)
            produced = deepcopy(incoming)

            context.framework_context = produced

            result = None
            message_id = None

            kwargs = self._native_run_kwargs(options, produced)
            self._install_tool_gate(native_agent, session, options)

            events = cast(
                AsyncGenerator[Any, None],
                native_agent.stream_async(content, **kwargs),
            )

            async with aclosing(events):
                async for event in events:

                    if "result" in event:
                        result = event["result"]

                    text = event.get("data")

                    if not structured_mode and isinstance(text, str) and text:

                        if message_id is None:
                            message_id = uuid4().hex

                            yield MessageStart(message_id=message_id)

                        yield TextDelta(
                            message_id=message_id,
                            content=text,
                        )

            if result is None:
                raise RuntimeError("Strands stream ended without a result")

            if result.stop_reason == "interrupt":
                paused = self._paused_reply(
                    agent,
                    session,
                    native_agent,
                    result,
                    incoming,
                    produced,
                    previous_record=record,
                )

                if message_id is not None:
                    yield MessageEnd(message_id=message_id)

                yield RunPaused(
                    run_id=paused.run_id,
                    agent=agent.name,
                    interruptions=paused.interruptions,
                )

                return

            # Validate completed execution.
            self._validate_completed_result(
                result,
                structured_mode=structured_mode,
            )
            self._finalize_session(
                agent.name,
                strands_session,
                native_agent,
            )

            try:
                self._store_framework_context(
                    session,
                    incoming,
                    produced,
                )
            except Exception as e:
                self._log_framework_context_stream_failure(session, e)

            if record is not None:
                PausedRunState.clear(session, record.id)

            if message_id is not None:
                yield MessageEnd(message_id=message_id)

            structured = AgentReplyAny.from_output(result.structured_output) if structured_mode else None

            if structured is not None:
                structured_message_id = uuid4().hex

                yield MessageStart(
                    message_id=structured_message_id,
                )

                yield TextDelta(
                    message_id=structured_message_id,
                    content=str(structured),
                )

                yield MessageEnd(
                    message_id=structured_message_id,
                )

        finally:
            if context is not None:
                context.reset()


class StrandsAgent(BaseAgent):
    """
    Agent Kernel wrapper for Strands agents.

    Maintains reusable agent configuration and creates
    a fresh native Strands Agent for each request.
    """

    RESERVED_RUN_OPTIONS = {
        "prompt": "Agent Kernel manages request and resume content",
        "callback_handler": "Agent Kernel manages native streaming",
    }

    def validate_run_options(self, options: Mapping[str, Any]) -> None:
        """Reject reserved and unsupported Strands run options."""
        super().validate_run_options(options)

        _validate_supported_run_options(options)
        _validate_invocation_state(options.get("invocation_state"))

    def __init__(
        self,
        name: str,
        runner: StrandsRunner,
        spec: StrandsAgentSpec,
    ) -> None:
        """
        Initialize a Strands agent wrapper.

        :param name: Name of the agent.
        :param runner: Runner associated with the agent.
        :param spec: Reusable Strands agent configuration.
        """
        super().__init__(name, runner)

        self._agent = replace(
            spec,
            tools=list(spec.tools),
        )

        names = self.get_tool_names()

        if len(names) != len(set(names)):
            raise ValueError("Duplicate Strands tool names")

        self._attach_system_tools()
        self._setup_system_prompt()

    @property
    def agent(self) -> StrandsAgentSpec:
        """Return the reusable agent specification."""
        return self._agent

    def create_native_agent(self) -> Agent:
        """Create a fresh native Strands Agent."""
        model = self.agent.model_factory()

        if not isinstance(model, Model):
            raise TypeError("model_factory must return a Strands Model")

        return Agent(
            name=self.name,
            description=self.agent.description,
            model=model,
            system_prompt=self.agent.system_prompt,
            tools=list(self.agent.tools),
            callback_handler=None,
            session_manager=None,
            background_tasks=False,
            load_tools_from_directory=False,
        )

    def get_description(self) -> str:
        """Return the agent description."""
        return self._native_description()

    def override_system_prompt(self, prompt: str) -> None:
        """Append additional system instructions."""
        if not prompt:
            return

        current = self.agent.system_prompt or ""

        if prompt in current:
            return

        self.agent.system_prompt = f"{current}\n\n{prompt}" if current else prompt

    def attach_tool(self, tool: Any) -> None:
        """Bind and attach a Python function."""
        [wrapped] = StrandsToolBuilder.bind([tool])

        if wrapped.tool_name in self.get_tool_names():
            raise ValueError(f"Duplicate tool name: {wrapped.tool_name}")

        self.agent.tools.append(wrapped)

    def _native_description(self) -> str:
        """Return the public agent description."""
        return self.agent.description

    def get_tool_names(self) -> list[str]:
        """Return the names of declared native tools."""
        names = []

        for declared in self.agent.tools:
            name = getattr(declared, "tool_name", None)
            spec = getattr(declared, "tool_spec", None)

            if not isinstance(name, str) or not name or not isinstance(spec, dict) or spec.get("name") != name:
                raise TypeError("Expected a named native Strands tool")

            names.append(name)

        return names

    def _tool_descriptions(self) -> dict[str, str]:
        """Return descriptions of declared tools."""
        return {tool.tool_name: tool.tool_spec.get("description", "") or "" for tool in self.agent.tools}

    @staticmethod
    def _native_tool_name(tool: Any) -> str | None:
        """Resolve a native tool name for collision checks."""
        name = getattr(tool, "tool_name", None)

        if isinstance(name, str):
            return name

        return BaseAgent._native_tool_name(tool)


class StrandsModule(Module):
    """
    Provides an Agent Kernel module for Strands Agents SDK.
    """

    def __init__(
        self,
        agents: list[StrandsAgentSpec],
        runner: StrandsRunner | None = None,
    ) -> None:
        """
        Initialize a Strands module.

        :param agents: Reusable Strands agent specifications.
        :param runner: Optional custom runner.
        """
        super().__init__()

        if runner is not None:
            self.runner = runner
        elif AKConfig.get().trace.enabled:
            traced_runner = Trace.get().strands()

            if not isinstance(traced_runner, StrandsRunner):
                raise TypeError("The configured tracer must return a StrandsRunner")

            self.runner = traced_runner
        else:
            self.runner = StrandsRunner()

        self.load(agents)

    def _wrap(
        self,
        agent: StrandsAgentSpec,
        agents: list[StrandsAgentSpec],
    ) -> BaseAgent:
        """
        Wrap a Strands agent specification.

        :param agent: Agent specification to wrap.
        :param agents: All agent specifications in the module.
        :return: Agent Kernel Strands agent.
        """
        if not isinstance(agent, StrandsAgentSpec):
            raise TypeError("StrandsModule requires StrandsAgentSpec instances")

        if not isinstance(agent.name, str) or not agent.name.strip():
            raise ValueError("Strands agents must have a non-empty name")

        return StrandsAgent(
            agent.name,
            self.runner,
            agent,
        )

    def load(
        self,
        agents: list[StrandsAgentSpec],
    ) -> StrandsModule:
        """
        Load and register Strands agents.

        :param agents: Agent specifications to load.
        :return: This module.
        """
        super().load(agents)
        return self
