from __future__ import annotations

import asyncio
import base64
import inspect
import logging
import re
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import aclosing
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import wraps
from typing import Any, ClassVar, cast, get_type_hints
from uuid import uuid4
from weakref import WeakValueDictionary

from pydantic import Field
from strands import Agent, tool
from strands.bidi import BidiAgent
from strands.bidi.models.model import AudioCapable, BidiModel
from strands.bidi.types.events import (
    BidiAudioDeltaEvent,
    BidiBargeInEvent,
    BidiConnectionStartEvent,
    BidiResponseStartEvent,
    BidiResponseStopEvent,
    BidiTextDeltaEvent,
    BidiTranscriptBlockEvent,
    BidiTranscriptDeltaEvent,
    BidiTranscriptStartEvent,
)
from strands.bidi.types.media import AudioDelta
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
from ...core.multimodal.source import AttachmentSource
from ...core.paused_run import (
    PausedRun,
    PausedRunState,
)
from ...core.util.error_util import user_facing_error_message
from ...realtime.base import RealtimeRunner as BaseRealtimeRunner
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

            tools.append(tool(cls._expose_agent_name(func), **options))

        return tools

    @staticmethod
    def _expose_agent_name(func: Callable) -> Callable:
        """
        Let the model fill a string parameter named ``agent``.

        Strands reserves that name: it hides the parameter from the model and passes its own Agent object. The
        parameter is renamed for Strands and aliased back, so the model still sees ``agent``.

        :param func: Generic tool function.
        :return: The function itself, or a wrapper when it takes an agent name.
        """
        if "agent" not in inspect.signature(func).parameters or get_type_hints(func).get("agent") not in (str, str | None):
            return func

        @wraps(func)
        def wrapper(**kwargs: Any) -> Any:
            if "agent_" in kwargs:
                kwargs["agent"] = kwargs.pop("agent_")
            return func(**kwargs)

        if inspect.iscoroutinefunction(func):
            inspect.markcoroutinefunction(wrapper)

        signature = inspect.signature(func)
        parameters = [
            (
                param.replace(name="agent_", default=Field(default=... if param.default is param.empty else param.default, alias="agent"))
                if param.name == "agent"
                else param
            )
            for param in signature.parameters.values()
        ]
        wrapper.__signature__ = signature.replace(parameters=parameters)  # type: ignore[attr-defined]
        wrapper.__annotations__ = {("agent_" if name == "agent" else name): hint for name, hint in func.__annotations__.items()}
        # Strands reads the parameter's description from the docstring, by name.
        wrapper.__doc__ = re.sub(r"(?m)^(\s*(?::param )?)agent(?=[^:\n]*:)", r"\1agent_", func.__doc__ or "")

        return wrapper


@dataclass
class StrandsAgentSpec:
    """
    Declares reusable configuration for a Strands agent.

    A fresh native Agent is created from this specification
    for each request or realtime call.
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

    def restore(
        self,
        agent_name: str,
        agent: Agent | BidiAgent,
    ) -> None:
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

    def save(
        self,
        agent_name: str,
        agent: Agent | BidiAgent,
    ) -> None:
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
        """Decode an inline base64 attachment and resolve its MIME type."""
        resolved = AttachmentSource.resolve(data, mime_type, "") if data else None
        if resolved is None:
            raise ValueError("Attachment data is empty")

        payload, mime, is_base64 = resolved
        if not is_base64:
            raise ValueError(
                "Strands attachments must be base64 data. OAK does not download HTTP, HTTPS or S3 attachments: "
                "retrieve the content in your application and send it as base64"
            )

        mime = mime.split(";", 1)[0].strip().lower()
        if not mime:
            raise ValueError("Attachment mime_type is required")

        try:
            return mime, base64.b64decode(payload, validate=True)
        except ValueError as exc:
            raise ValueError("Attachment contains invalid base64 data") from exc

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


class StrandsRealtimeRunner(BaseRealtimeRunner):
    """
    Runs realtime conversations using the native
    Strands BidiAgent.

    The native SDK manages model communication,
    tool execution and provider reconnection.
    """

    _issued_models: ClassVar[WeakValueDictionary[int, BidiModel]] = WeakValueDictionary()

    def __init__(self) -> None:
        super().__init__(FRAMEWORK)

        self._log = logging.getLogger("ak.strands.realtime")

        self._native_agent: BidiAgent | None = None
        self._listen_task: asyncio.Task | None = None

        self._strands_session: StrandsSession | None = None
        self._agent_name: str | None = None

        self._response_id: str | None = None
        self._assistant_output_in_flight = False
        self._interrupted = False
        self._failed = False

    def _configure_audio(
        self,
        model: BidiModel,
    ) -> None:
        """Configure the native model's audio sample rates."""

        if not isinstance(model, AudioCapable):
            raise TypeError("Realtime Strands models must support audio")

        config = model.get_audio_config()

        for stream in (config["input"], config["output"]):

            if stream["format"] != "pcm":
                raise ValueError("Strands realtime requires PCM audio")

            if stream["channels"] != 1:
                raise ValueError("Strands realtime requires mono audio")

            if not isinstance(stream["sample_rate"], int) or stream["sample_rate"] <= 0:
                raise ValueError("Invalid Strands audio sample rate")

        self.input_sample_rate = config["input"]["sample_rate"]
        self.output_sample_rate = config["output"]["sample_rate"]

    async def append_audio(
        self,
        base64_audio: str,
    ) -> None:
        """Send an audio chunk to the native BidiAgent."""

        if self._native_agent is None:
            raise RuntimeError("Strands realtime session is not connected")

        audio_bytes = base64.b64decode(
            base64_audio,
            validate=True,
        )

        await self._native_agent.send(
            AudioDelta(
                format="pcm",
                source={"bytes": audio_bytes},
            )
        )

    async def send_text(self, text: str) -> None:
        """Send text to the native BidiAgent."""

        if self._native_agent is None:
            raise RuntimeError("Strands realtime session is not connected")

        await self._native_agent.send(text)

    def _save_snapshot(self) -> None:
        """Save the native conversation state, unless the call failed."""

        if self._failed:
            return

        if self._strands_session is not None and self._native_agent is not None and self._agent_name is not None:
            self._strands_session.save(
                self._agent_name,
                self._native_agent,
            )

    async def _listen(self) -> None:
        """Receive native Strands events in order."""

        if self._native_agent is None:
            return

        try:
            async with aclosing(self._native_agent.receive()) as events:
                async for event in events:
                    await self._handle_event(event)

        except asyncio.CancelledError:
            raise

        except Exception as exc:
            self._failed = True
            await self._report_listen_failed(f"Strands realtime session error: {exc}")
            return

        self._failed = True
        await self._report_listen_ended("Strands realtime session ended")

    async def _handle_event(self, event: Any) -> None:
        """Translate native Strands events into AK realtime events."""

        if self._callback is None:
            raise RuntimeError("Strands realtime callback is not initialized")

        kind = BaseRealtimeRunner.Event

        if isinstance(event, (BidiConnectionStartEvent, BidiResponseStartEvent)):
            # An open response here was cut off by a connection restart.
            if self._response_id is not None:
                await self._finish_response("interrupted")

            if isinstance(event, BidiResponseStartEvent):
                self._response_id = event.response_id

        elif isinstance(event, BidiAudioDeltaEvent):
            self._assistant_output_in_flight = True

            await self._callback(
                kind.AUDIO_DELTA,
                {
                    "delta": event.audio,
                    "message_id": self._response_id or event.content_id,
                },
            )

        elif isinstance(event, BidiTranscriptDeltaEvent):
            if event.role == "assistant":
                self._assistant_output_in_flight = True

                await self._callback(
                    kind.TRANSCRIPT_DELTA,
                    {
                        "delta": event.delta,
                        "message_id": self._response_id or event.content_id,
                    },
                )

        elif isinstance(event, BidiTextDeltaEvent):
            self._assistant_output_in_flight = True

            await self._callback(
                kind.TRANSCRIPT_DELTA,
                {
                    "delta": event.delta,
                    "message_id": self._response_id or event.content_id,
                },
            )

        elif isinstance(event, BidiTranscriptStartEvent):
            if event.role == "user" and not self._assistant_output_in_flight:
                await self._callback(kind.SPEECH_STARTED, {})

        elif isinstance(event, BidiTranscriptBlockEvent):
            if event.role == "user" and event.transcript.strip():
                await self._callback(
                    kind.INPUT_TRANSCRIPT,
                    {
                        "text": event.transcript.strip(),
                        "message_id": event.content_id,
                    },
                )

                if self._response_id is None:
                    self._save_snapshot()

        elif isinstance(event, BidiBargeInEvent):
            self._assistant_output_in_flight = False

            if self._response_id is not None:
                self._interrupted = True
                await self._callback(kind.INTERRUPT, {})
            else:
                # No done follows here, and the edge needs one after an interrupt.
                await self._callback(kind.SPEECH_STARTED, {})

        elif isinstance(event, BidiResponseStopEvent):
            if event.response_id == self._response_id:
                await self._finish_response("interrupted" if self._interrupted else "completed")

    async def _finish_response(self, status: str) -> None:
        """Persist conversation state and report response completion."""

        if self._callback is None:
            raise RuntimeError("Strands realtime callback is not initialized")

        self._save_snapshot()

        self._response_id = None
        self._assistant_output_in_flight = False
        self._interrupted = False

        await self._callback(
            BaseRealtimeRunner.Event.DONE,
            {"status": status},
        )

    @staticmethod
    def _install_tool_gate(
        native_agent: BidiAgent,
        session: Session,
    ) -> None:
        """Enforce realtime tool permissions. The tool filter is published after connect()."""

        def before_tool_call(event: BeforeToolCallEvent) -> None:
            try:
                if Runtime.access_gate() is not None and ToolGate.current(session) is None:
                    event.cancel_tool = "Tool permissions are not available"
                    return

                name = event.tool_use["name"]
                selected = event.selected_tool

                reason = ToolGate.refusal(name, session)

                if reason is None and selected is not None and selected.tool_name != name:
                    reason = ToolGate.refusal(selected.tool_name, session)

                if reason is not None:
                    event.cancel_tool = reason

            except Exception as error:
                event.cancel_tool = f"{ToolGate.FAILED}: {type(error).__name__}"

        native_agent.add_hook(
            before_tool_call,
            BeforeToolCallEvent,
            order=HookOrder.SDK_LAST,
        )

    @classmethod
    def _claim_model(cls, model: BidiModel) -> None:
        """Prevent model reuse across realtime connections."""

        if id(model) in cls._issued_models:
            raise ValueError("Strands realtime model_factory must return a fresh model instance for each call")

        cls._issued_models[id(model)] = model

    @staticmethod
    def _raise_on_stream_end(model: BidiModel) -> None:
        """Raise when the provider closes the stream, because BidiAgent.receive() would wait forever."""

        receive = model.receive

        async def receive_or_raise() -> AsyncGenerator[Any, None]:
            async for event in receive():
                yield event

            raise ConnectionError("The model provider closed the realtime connection")

        model.receive = receive_or_raise  # type: ignore[method-assign]

    async def connect(
        self,
        session: Session,
        agent: BaseAgent,
        callback: Callable,
    ) -> None:
        """Establish a native Strands realtime connection."""

        if not isinstance(agent, StrandsAgent):
            raise TypeError("Realtime Strands requires a StrandsAgent")

        if self._native_agent is not None or self._closing:
            raise RuntimeError("Strands realtime runner cannot be reused")

        self._callback = callback
        self._speaker = agent.name
        self._roster = self.team(agent)
        self._agent_name = agent.name

        StrandsRunner()._ensure_no_pending_run(agent, session)

        options = await agent.resolve_run_options(session, [])

        unsupported = set(options) - {"invocation_state"}

        if unsupported:
            raise ValueError("Unsupported Strands realtime options: " + ", ".join(sorted(unsupported)))

        invocation_state = options.get("invocation_state")

        _validate_invocation_state(invocation_state)

        invocation_state = deepcopy(invocation_state)

        if invocation_state is not None:
            invocation_state.pop("framework_context", None)

        model = await asyncio.to_thread(agent.agent.model_factory)

        if not isinstance(model, BidiModel):
            raise TypeError("Strands realtime requires a BidiModel")

        self._configure_audio(model)
        self._claim_model(model)
        self._raise_on_stream_end(model)

        native_agent = agent.create_native_bidi_agent(model)

        self._strands_session = StrandsRunner._session(session)

        if self._strands_session is not None:
            self._strands_session.restore(
                agent.name,
                native_agent,
            )

        self._install_tool_gate(native_agent, session)

        self._native_agent = native_agent

        try:
            await native_agent.start(
                invocation_state=invocation_state,
            )

        except (Exception, asyncio.CancelledError):
            try:
                await native_agent.stop()
            except Exception:
                self._log.exception("Failed to clean up Strands realtime startup")
            finally:
                self._native_agent = None
                self._closing = True

            raise

        self._listen_task = asyncio.create_task(self._listen())

    async def disconnect(self) -> None:
        """Close the native Strands realtime connection."""

        self._closing = True

        task, self._listen_task = self._listen_task, None

        await self._cancel_and_wait(task)

        try:
            if self._native_agent is not None:
                try:
                    await self._native_agent.stop()
                finally:
                    self._save_snapshot()

        finally:
            self._native_agent = None
            self._strands_session = None
            self._agent_name = None
            self._response_id = None
            self._assistant_output_in_flight = False
            self._interrupted = False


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
        realtime_runner_cls: type[BaseRealtimeRunner] | None = None,
    ) -> None:
        """
        Initialize a Strands agent wrapper.

        :param name: Name of the agent.
        :param runner: Runner associated with the agent.
        :param spec: Reusable Strands agent configuration.
        :param realtime_runner_cls: Optional realtime runner class for this agent.
        """
        super().__init__(name, runner, realtime_runner_cls)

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

        if isinstance(model, BidiModel):
            raise TypeError("BidiModel requires realtime execution mode (execution.mode: realtime); use a text Model here")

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

    def create_native_bidi_agent(
        self,
        model: BidiModel,
    ) -> BidiAgent:
        """Create a fresh native Strands BidiAgent."""

        if not isinstance(model, BidiModel):
            raise TypeError("Realtime execution requires a Strands BidiModel")

        return BidiAgent(
            name=self.name,
            description=self.agent.description,
            model=model,
            system_prompt=self.agent.system_prompt,
            tools=list(self.agent.tools),
            session_manager=None,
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
        realtime_runner_cls: type[BaseRealtimeRunner] | None = None,
    ) -> None:
        """
        Initialize a Strands module.

        :param agents: Reusable Strands agent specifications.
        :param runner: Optional custom runner.
        :param realtime_runner_cls: Optional realtime runner class for ``execution.mode: realtime``; defaults to
            the Strands realtime runner, or the configured tracer's traced one when tracing is enabled.
        """
        super().__init__()

        needs_tracer = runner is None or realtime_runner_cls is None
        tracer = Trace.get() if needs_tracer and AKConfig.get().trace.enabled else None

        if runner is not None:
            self.runner = runner
        elif tracer is not None:
            traced_runner = tracer.strands()

            if not isinstance(traced_runner, StrandsRunner):
                raise TypeError("The configured tracer must return a StrandsRunner")

            self.runner = traced_runner
        else:
            self.runner = StrandsRunner()

        if realtime_runner_cls is not None:
            self.realtime_runner_cls = realtime_runner_cls
        elif tracer is not None and (traced_realtime := tracer.strands_realtime()) is not None:
            self.realtime_runner_cls = traced_realtime
        else:
            self.realtime_runner_cls = StrandsRealtimeRunner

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
            realtime_runner_cls=self.realtime_runner_cls,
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
