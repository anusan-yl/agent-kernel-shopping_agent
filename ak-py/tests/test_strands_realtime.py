"""The Strands realtime runner on the SDK's real ``BidiAgent``, over a scripted offline ``BidiModel``."""

import asyncio
import base64

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from strands.bidi.models.model import AudioCapable, BidiModel, ConnectionTimeoutError
from strands.bidi.types.content import BidiMessage
from strands.bidi.types.events import (
    BidiAudioDeltaEvent,
    BidiBargeInEvent,
    BidiConnectionStartEvent,
    BidiResponseStartEvent,
    BidiResponseStopEvent,
    BidiToolUseBlocksEvent,
    BidiTranscriptDeltaEvent,
    BidiTranscriptStartEvent,
    BidiTranscriptStopEvent,
)
from strands.bidi.types.media import AudioDelta
from strands.telemetry.tracer import Tracer

from agentkernel.core import Principal, Runtime, Session, ToolFilter
from agentkernel.core.config import AKConfig
from agentkernel.core.model import AccessLevel
from agentkernel.core.session.in_memory import InMemorySessionStore
from agentkernel.core.tool import SystemToolFactory
from agentkernel.framework.strands.strands import StrandsAgent, StrandsRunner
from agentkernel.realtime.testing import RealtimeRunnerContract, RecordedEvents
from agentkernel.strands import StrandsAgentSpec, StrandsRealtimeRunner, StrandsToolBuilder
from agentkernel.trace.base import TracedRealtimeRunner
from agentkernel.trace.otel import OTelRealtimeCallSpan

AUDIO = base64.b64encode(b"\x01\x00" * 240).decode()
END = object()


class ScriptedModel(BidiModel, AudioCapable):
    """A provider whose connection plays what the test feeds it. ``END`` closes the stream without an error."""

    def __init__(self, input_rate=16000, output_rate=24000, channels=1, audio_format="pcm", start_error=None, start_gate=None):
        self.config = {"model_id": "scripted"}
        self.audio = {
            "input": {"sample_rate": input_rate, "channels": channels, "format": audio_format},
            "output": {"sample_rate": output_rate, "channels": channels, "format": audio_format},
        }
        self.start_errors = [start_error]
        self.start_gate = start_gate
        self.starting = asyncio.Event()
        self.histories = []
        self.stops = 0
        self.is_open = False
        self.events = asyncio.Queue()
        self.sent = asyncio.Queue()

    def get_config(self):
        return self.config

    def update_config(self, **config):
        self.config.update(config)

    def get_audio_config(self):
        return self.audio

    async def start(self, system_prompt=None, tools=None, messages=None, **kwargs):
        self.is_open = True
        self.starting.set()
        if self.start_gate is not None:
            await self.start_gate.wait()
        error = self.start_errors.pop(0) if self.start_errors else None
        if error is not None:
            raise error
        self.histories.append([dict(message) for message in messages or []])
        self.events = asyncio.Queue()

    async def stop(self):
        self.stops += 1
        self.is_open = False
        self.events.put_nowait(END)

    async def receive(self):
        events = self.events
        yield BidiConnectionStartEvent("connection", "scripted")
        while (item := await events.get()) is not END:
            if isinstance(item, Exception):
                raise item
            yield item

    async def send(self, content):
        self.sent.put_nowait(content)

    def feed(self, *items):
        for item in items:
            self.events.put_nowait(item)


class Events(RecordedEvents):
    async def count(self, kind, number):
        async def wait():
            while len(self.of(kind)) < number:
                self._changed.clear()
                await self._changed.wait()

        await asyncio.wait_for(wait(), 5)


def audio(content_id="a-1"):
    return BidiAudioDeltaEvent(AUDIO, "pcm", 24000, 1, content_id)


def said(role, text, content_id):
    return [
        BidiTranscriptStartEvent(role, content_id),
        BidiTranscriptDeltaEvent(text, role, content_id),
        BidiTranscriptStopEvent(role, content_id),
    ]


def turn(response_id="r-1", text="Hello", heard=None):
    """One turn in Nova Sonic's order: the response opens before the caller's transcript."""
    user = said("user", heard, f"{response_id}-user") if heard else []
    return [
        BidiResponseStartEvent(response_id),
        *user,
        audio(f"{response_id}-audio"),
        *said("assistant", text, f"{response_id}-text"),
        BidiResponseStopEvent(response_id),
    ]


def tool_call(name, call_id="call-1", **arguments):
    return BidiToolUseBlocksEvent([{"toolUseId": call_id, "name": name, "input": arguments}])


def texts(messages):
    return [block["text"] for message in messages for block in message["content"] if "text" in block]


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setattr(SystemToolFactory, "get_all", staticmethod(lambda agent_name=None: []))
    monkeypatch.setattr(SystemToolFactory, "get_system_prompt_suffix", staticmethod(lambda agent_name=None: ""))
    monkeypatch.setattr(AKConfig.get().trace, "enabled", False)
    with Runtime(InMemorySessionStore()):
        yield


class Call:
    """One runner connected to one scripted model."""

    def __init__(self, model=None, *, session=None, tools=(), name="voice", runner=None, factory=None):
        self.model = model or ScriptedModel()
        self.session = session or Session("call")
        self.runner = runner or StrandsRealtimeRunner()
        self.events = Events()
        spec = StrandsAgentSpec(name=name, model_factory=factory or (lambda: self.model), tools=StrandsToolBuilder.bind(list(tools)))
        # Built without a module, which would register the name: one test opens several calls to agents of the same name.
        self.agent = StrandsAgent(name, StrandsRunner(), spec, realtime_runner_cls=type(self.runner))

    async def connect(self):
        await self.runner.connect(self.session, self.agent, self.events)

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, *_):
        await self.runner.disconnect()

    async def tool_result(self):
        message = await asyncio.wait_for(self.model.sent.get(), 5)
        assert isinstance(message, BidiMessage)
        [result] = message.content
        return result


class TestStrandsRealtimeRunnerContract(RealtimeRunnerContract):
    def make_runner(self):
        return StrandsRealtimeRunner()

    async def _start(self, runner, callback, model):
        self.call = Call(model, runner=runner)
        self.call.events = callback
        await self.call.connect()

    async def start_call(self, runner, callback):
        await self._start(runner, callback, ScriptedModel())

    async def speak(self, runner):
        self.call.model.feed(*turn())

    async def start_invalid_call(self, runner, callback):
        await self._start(runner, callback, ScriptedModel(channels=2))

    async def start_failing_call(self, runner, callback):
        await self._start(runner, callback, ScriptedModel(start_error=RuntimeError("no credentials")))

    async def fail_native_session(self, runner):
        self.call.model.feed(RuntimeError("provider failed"))

    def nothing_opened(self, runner):
        return runner._native_agent is None and runner._listen_task is None and not self.call.model.is_open


class TestLifecycle:

    @pytest.mark.asyncio
    async def test_a_cancelled_startup_closes_the_provider(self):
        call = Call(ScriptedModel(start_gate=asyncio.Event()))
        connecting = asyncio.create_task(call.connect())
        await call.model.starting.wait()
        connecting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await connecting
        assert not call.model.is_open
        assert call.runner._native_agent is None and call.runner._listen_task is None
        await call.runner.disconnect()

    @pytest.mark.asyncio
    async def test_a_provider_that_closes_the_stream_fails_the_call_instead_of_hanging(self):
        async with Call() as call:
            call.model.feed(*turn(), END)
            await call.events.until("error")
        assert call.events.kinds()[-1] == "error"
        assert "closed the realtime connection" in call.events.of("error")[0]["message"]


class TestAudioAndEvents:
    @pytest.mark.asyncio
    async def test_caller_audio_and_text_reach_the_model(self):
        async with Call() as call:
            await call.runner.append_audio(AUDIO)
            await call.runner.send_text("hello")
            delta, message = call.model.sent.get_nowait(), call.model.sent.get_nowait()
        assert isinstance(delta, AudioDelta)
        assert (delta.format, delta.source) == ("pcm", {"bytes": base64.b64decode(AUDIO)})
        assert [block.text for block in message.content] == ["hello"]

    @pytest.mark.asyncio
    async def test_a_turn_maps_to_one_message_and_one_done(self):
        async with Call() as call:
            call.model.feed(*turn("r-1", "Hello", heard=" hi there "), *turn("r-2", "Again"))
            await call.events.count("done", 2)
        first = [
            ("speech_started", {}),
            ("input_transcript", {"text": "hi there", "message_id": "r-1-user"}),
            ("audio_delta", {"delta": AUDIO, "message_id": "r-1"}),
            ("transcript_delta", {"delta": "Hello", "message_id": "r-1"}),
            ("done", {"status": "completed"}),
        ]
        assert call.events.events[:5] == first
        assert [data["message_id"] for data in call.events.of("audio_delta") + call.events.of("transcript_delta")] == ["r-1", "r-2", "r-1", "r-2"]
        assert len(call.events.of("done")) == 2


class TestInterruptionAndRestart:
    @pytest.mark.asyncio
    async def test_a_barge_in_during_a_response_ends_it_as_interrupted_and_the_next_one_completes(self):
        async with Call() as call:
            call.model.feed(BidiResponseStartEvent("r-1"), audio(), BidiBargeInEvent(), BidiResponseStopEvent("r-1"), *turn("r-2"))
            await call.events.count("done", 2)
        assert call.events.kinds()[:3] == ["audio_delta", "interrupt", "done"]
        assert [data["status"] for data in call.events.of("done")] == ["interrupted", "completed"]

    @pytest.mark.asyncio
    async def test_a_barge_in_after_the_response_is_no_interrupt_as_no_done_would_follow_it(self):
        async with Call() as call:
            call.model.feed(*turn(), BidiBargeInEvent())
            await call.events.until("speech_started")
        assert "interrupt" not in call.events.kinds()

    @pytest.mark.asyncio
    async def test_a_restart_during_a_response_ends_it_once_as_interrupted(self):
        async with Call() as call:
            call.model.feed(BidiResponseStartEvent("r-1"), audio(), ConnectionTimeoutError("time limit"))
            await call.events.until("done")
            call.model.feed(*turn("r-2"))
            await call.events.count("done", 2)
        assert [data["status"] for data in call.events.of("done")] == ["interrupted", "completed"]
        assert "error" not in call.events.kinds()


class TestToolAuthorization:
    @pytest.fixture
    def ran(self):
        return []

    @pytest.fixture
    def call(self, ran):
        def lookup(value: str) -> str:
            """Look a value up."""
            ran.append(("lookup", value))
            return "found"

        def refund(value: str) -> str:
            """Refund an order."""
            ran.append(("refund", value))
            return "refunded"

        return lambda: Call(tools=[lookup, refund])

    @staticmethod
    def allow(call, *names):
        """Publish the call's filter, as the pool does after ``connect()``."""
        tool_filter = ToolFilter(level=AccessLevel.WRITE, allowed=frozenset(names), reasons={})
        Runtime.current()._publish(call.agent, call.session, Principal(subject="alice", provider="oidc", namespace="n"), tool_filter)

    async def use(self, call, name, call_id="call-1"):
        call.model.feed(tool_call(name, call_id, value="7"))
        return await call.tool_result()

    @pytest.mark.asyncio
    async def test_a_filter_published_after_connect_and_changed_during_the_call_is_followed(self, call, ran):
        async with call() as call:
            self.allow(call, "lookup")
            allowed, denied = await self.use(call, "lookup", "1"), await self.use(call, "refund", "2")
            self.allow(call, "refund")
            now_denied, now_allowed = await self.use(call, "lookup", "3"), await self.use(call, "refund", "4")
        assert [result.status for result in (allowed, denied, now_denied, now_allowed)] == ["success", "error", "error", "success"]
        assert ran == [("lookup", "7"), ("refund", "7")]
        assert not {"tool_call", "error"} & set(call.events.kinds())

    @pytest.mark.asyncio
    async def test_with_authorization_and_no_published_filter_no_tool_runs(self, call, ran, authorization):
        authorization(grants=[{"subjects": ["group:support"], "agents": ["voice"], "level": "admin"}])
        async with call() as call:
            result = await self.use(call, "lookup")
        assert result.status == "error" and ran == []


class TestIsolationAndPersistence:
    @pytest.mark.asyncio
    async def test_a_reused_model_is_rejected_and_the_call_using_it_goes_on(self):
        async with Call() as first:
            second = Call(factory=lambda: first.model)
            with pytest.raises(ValueError, match="fresh model instance"):
                await second.connect()
            await second.runner.disconnect()
            assert first.model.is_open and first.model.stops == 0
            first.model.feed(*turn())
            await first.events.until("done")

    @pytest.mark.asyncio
    async def test_the_next_call_of_the_session_and_agent_gets_the_history_and_no_other_does(self):
        session = Session("s")
        async with Call(session=session) as first:
            first.model.feed(*turn("r-1", "Hello Ann", heard="I am Ann"))
            await first.events.until("done")
        async with Call(session=session) as again, Call(session=session, name="other") as agent, Call() as stranger:
            assert texts(again.model.histories[0]) == ["I am Ann", "Hello Ann"]
            assert agent.model.histories == stranger.model.histories == [[]]
        assert AUDIO not in repr(session.get("strands")._snapshots)

    @pytest.mark.asyncio
    async def test_a_failed_call_keeps_the_last_finished_turn(self):
        session = Session("s")
        async with Call(session=session) as call:
            call.model.feed(*turn(), BidiResponseStartEvent("r-2"), BidiTranscriptStartEvent("assistant", "x"), RuntimeError("provider failed"))
            await call.events.until("error")
        assert texts(session.get("strands")._snapshots["voice"]["data"]["messages"]) == ["Hello"]

        with pytest.raises(RuntimeError):
            await Call(ScriptedModel(start_error=RuntimeError("no route")), session=session).connect()
        assert texts(session.get("strands")._snapshots["voice"]["data"]["messages"]) == ["Hello"]


class TestTracing:
    @pytest.fixture
    def spans(self, monkeypatch):
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        native = Tracer()
        native.tracer_provider, native.tracer = provider, provider.get_tracer("strands")
        monkeypatch.setattr("strands.telemetry.tracer._tracer_instance", native)

        class Traced(TracedRealtimeRunner, StrandsRealtimeRunner):
            SPAN_NAME = "Agent Kernel Strands realtime"

            def _start_call_span(self, session, agent):
                return OTelRealtimeCallSpan(provider.get_tracer("ak"), self.SPAN_NAME, {"session_id": session.id})

        self.runner_cls = Traced
        return lambda: {span.name: span for span in exporter.get_finished_spans()}

    @pytest.mark.asyncio
    async def test_native_session_response_and_tool_spans_nest_under_one_call_span(self, spans):
        def lookup() -> str:
            """Look up."""
            return "found"

        async with Call(tools=[lookup], runner=self.runner_cls()) as call:
            call.model.feed(BidiResponseStartEvent("r-1"), audio(), tool_call("lookup"))
            await call.tool_result()
            call.model.feed(BidiBargeInEvent(), BidiResponseStopEvent("r-1"))
            await call.events.until("done")
            assert "Agent Kernel Strands realtime" not in spans()
        finished = spans()
        root, session = finished["Agent Kernel Strands realtime"], finished["bidi_session voice"]
        assert root.attributes["session_id"] == "call" and root.status.status_code is not StatusCode.ERROR
        assert session.parent.span_id == root.context.span_id
        assert len(session.events) == 1  # the barge-in
        for name in ("bidi_response", "execute_tool lookup"):
            assert finished[name].parent.span_id == session.context.span_id
