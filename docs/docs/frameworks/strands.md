---
sidebar_position: 10
---

# Strands Agents SDK

Integrate the [Strands Agents SDK](https://strandsagents.com/) with
Open Agent Kernel (OAK). Strands provides a model-driven approach to
building AI agents with native tool calling, conversation management,
streaming and human-in-the-loop capabilities.

OAK integrates Strands through a reusable agent specification and
creates a fresh native agent for each execution.

## Installation

```bash
uv add "agentkernel[cli,strands]"
```

Configure the credentials required by your chosen model provider.
For Amazon Bedrock, configure AWS credentials, region and access
to the selected model.

## Basic Usage

```python
from strands.models import BedrockModel

from agentkernel.cli import CLI
from agentkernel.strands import (
    StrandsAgentSpec,
    StrandsModule,
    StrandsToolBuilder,
)


def get_weather(city: str) -> str:
    """Returns the weather for a city."""
    return f"The weather in {city} is sunny."


general = StrandsAgentSpec(
    name="general",
    description="Agent for general and weather questions",
    model_factory=lambda: BedrockModel(),
    system_prompt="You are a helpful assistant.",
    tools=StrandsToolBuilder.bind([get_weather]),
)

module = StrandsModule([general])

if __name__ == "__main__":
    CLI.main()
```

`StrandsAgentSpec` defines the reusable configuration of an agent:

| Parameter | Description |
|-----------|-------------|
| `name` | Unique name of the agent |
| `model_factory` | Callable that returns a Strands Model |
| `description` | Public description of the agent |
| `system_prompt` | Instructions provided to the model |
| `tools` | Named Strands tool objects, such as native `@tool` functions or tools returned by `StrandsToolBuilder.bind()` |

The model factory is called for every execution and resume,
never during module registration.

## Tool Binding

`StrandsToolBuilder.bind()` converts Python functions into native
Strands tools using the SDK's tool decorator.

```python
def get_price(product: str) -> int:
    """Returns the price of a product."""
    return 1000


tools = StrandsToolBuilder.bind([get_price])
```

Additional keyword arguments are passed to the native tool decorator.

Tools created using the Strands SDK's own `@tool` decorator can
also be supplied directly through `StrandsAgentSpec.tools`.

Tool names must be unique within an agent.

Module-path strings, file paths and native tool-provider objects
cannot be supplied directly through `StrandsAgentSpec.tools`.

## Multi-Agent System

Multiple Strands agents can be registered in a single module.

```python
shopping = StrandsAgentSpec(
    name="shopping",
    description="Handles shopping requests",
    model_factory=lambda: BedrockModel(),
    tools=StrandsToolBuilder.bind([get_price]),
)

support = StrandsAgentSpec(
    name="support",
    description="Handles customer support requests",
    model_factory=lambda: BedrockModel(),
)

StrandsModule([shopping, support])
```

Each registered agent maintains its own conversation snapshot and
native state, even when multiple agents use the same OAK session.

The session's framework context is shared by all agents in that session.

Registration alone does not establish automatic agent delegation
or handoffs.

## Conversations and Sessions

Strands agents maintain conversation history and state within the
native agent instance.

OAK uses the SDK's snapshot mechanism to preserve this state
between executions:

1. Create a fresh native Strands agent.
2. Restore the agent's previous snapshot from the OAK session.
3. Execute the request.
4. Capture the updated snapshot after successful execution.
5. Persist the session through the configured OAK session store.

Snapshots are stored separately for each agent in the session.

The snapshot mechanism preserves conversation messages, agent state
and other state included in the SDK's session snapshot preset.

Failures or stream closure before the snapshot is committed
leave the previously committed conversation snapshot unchanged.
External side effects of tools that already ran are not rolled back.

Session snapshots grow with conversation history. Applications
should account for the storage limits of their configured
session backend.

## Structured Output

Strands supports structured output using Pydantic models.
Configure `structured_output_model` through the module's
run options.

```python
from pydantic import BaseModel


class ProductOutput(BaseModel):
    product: str
    price: int
    available: bool


module.run_options(
    general,
    structured_output_model=ProductOutput,
)
```

Agent Kernel converts the native structured output into
`AgentReplyAny`.

When `structured_output_model` is configured, streaming suppresses
intermediate text and emits the completed structured result as one
JSON text message. Clients must parse that text to obtain the object.
Ordinary text streaming remains incremental.

Structured JSON is delivered only after completion; this adapter
does not expose incremental structured-output previews.

If execution completes without the requested structured output,
the adapter reports an error without committing the completed
conversation snapshot.

The optional `structured_output_prompt` run option can be
used to customize the structured output instructions.

## Streaming

Text streaming is supported through OAK streaming transports,
including `rest_streaming` and `websocket_streaming`.

The runner uses the native `Agent.stream_async()` method and maps
text output to OAK stream events:

- `MessageStart`
- `TextDelta`
- `MessageEnd`
- `RunPaused` when human input is required

Dedicated tool-call, tool-result and reasoning stream events
are not currently mapped by this adapter.

## Image and Document Attachments

The adapter accepts base64 images through `AgentRequestImage`
and base64 documents through `AgentRequestFile`.

Raw base64 requires `mime_type`. A base64 data URI supplies its own
MIME type, which takes precedence over `mime_type`.

The adapter accepts only base64 data, so HTTP, HTTPS and S3 URIs are
rejected with an error. Retrieve the content in your application and
send it as base64:

```python
import base64

import boto3

from agentkernel.core.model import AgentRequestFile, AgentRequestText

raw = boto3.client("s3").get_object(Bucket="my-bucket", Key="order.txt")["Body"].read()

requests = [
    AgentRequestText(prompt="What is the order status in this document?"),
    AgentRequestFile(
        name="order.txt",
        file_data=base64.b64encode(raw).decode(),
        mime_type="text/plain",
    ),
]
```

When `multimodal.enabled` is true, OAK stores the attachment and gives the
agent its description and ID instead of the bytes. See
[Multimodal Attachments](/docs/advanced/multimodal#the-analyze_attachments-system-tool)
for the file types the agent can then analyze.

The adapter maps PNG, JPEG, GIF and WebP images, and PDF, CSV,
DOC, DOCX, XLS, XLSX, HTML, TXT and Markdown documents into
native Strands content blocks. Actual format support and size
limits depend on the selected provider and model.

The adapter does not extract document text or convert file formats.

Image requests can include a prompt. Include accompanying text
with documents when required by the provider.

Documents receive neutral names such as `Document 1`.
Attachment bytes are retained in conversation snapshots and
contribute to session storage size.

## Per-run context/state

Initialize the framework context on the OAK session before execution,
for example in a pre-hook:

```python
session.set_framework_context({"cart": []})
```

A bound tool can access and modify the context:

```python
from agentkernel.core import ToolContext


def add_item(item: str) -> str:
    """Adds an item to the shopping cart."""
    context = ToolContext.get().framework_context
    context["cart"].append(item)
    return "Item added"
```

Native Strands tools using `context=True` can access the same context
through `tool_context.invocation_state["framework_context"]`.

Context changes are written back to the session after successful
execution or when a paused run is saved.

Write-back merges top-level keys over the stored context.
Deleting a top-level key from the working context does not remove
that key from the stored context.

Context values must be pickle-serializable. If context write-back
fails, the runner logs the failure and retains the previously stored
context without discarding the completed conversation or paused run.

## Native run options

Use `Module.run_options()` to configure native options for an agent.

```python
module.run_options(
    general,
    invocation_state={"customer_id": "C001"},
)
```

The following native options are supported:

- `invocation_state`
- `idempotency_token`
- `invocation_context`
- `structured_output_model`
- `structured_output_prompt`

Unsupported options are rejected.

The runner manages the `framework_context` entry in `invocation_state`.
A caller-supplied value for that key is discarded. The runner supplies
the session's framework context when it is initialized.

Custom application data should use other keys.

The following keys are reserved in `invocation_state` because they
can overwrite native stream-event fields: `data`, `delta`,
`current_tool_use`, `message`, `result`, `event`, `type`,
`reasoningText` and `citation`.

Place application fields with these names under a nested key,
for example `invocation_state={"app": {"data": "value"}}`.

Although `idempotency_token` is forwarded to Strands, it does not
deduplicate OAK requests because each execution creates a fresh
native agent. Applications must provide their own request and
side-effect deduplication.

## Human in the loop

The Strands adapter supports pause and resume through the SDK's
native interrupt mechanism.

When an execution requires human input, OAK stores the interrupted
agent snapshot and returns a paused reply or a `RunPaused` stream event.

To continue, submit an `AgentResumeRequestAny` request
(`type: "resume"`) containing the human decisions through the same
agent and OAK session.

Use `Runtime.run()` for regular execution or `Runtime.stream()`
for streaming execution. The runtime dispatches the request to
the runner's resume implementation.

Pending interruptions can be answered together or individually.
If only some interruptions are answered, the execution may pause
again for the remaining interruptions.
Remaining interruptions retain their original interruption IDs.
If you supply a `run_id`, use the one returned by the latest paused
reply. When omitted, OAK can resolve the paused run using the
interruption IDs.

Each decision forwards one value to the native interrupt:
`status` if provided, otherwise `payload`, otherwise `message`.

A message supplied together with a status or payload is not forwarded.
Combining status and payload in the same decision is rejected.

If the resumed execution pauses again, the previous paused run
is replaced by the new paused run.

The replacement is not atomic. If registering the new paused run
fails after the previous record is cleared, the previous paused
record can be lost.

Retrying a failed resume can repeat tool side effects that occurred
before the failure. Tools that change external systems should use
idempotency keys or another mechanism to prevent duplicate effects.

New content must not be submitted alongside an interruption response.
Resume the paused execution before sending another request to the
same agent.

The `needs_approval=True` tool-binding option is not currently
supported. Raise an interrupt inside a native Strands tool instead:

```python
from strands import tool
from strands.types.tools import ToolContext as NativeToolContext


@tool(context=True)
def approve_order(
    order_id: str,
    tool_context: NativeToolContext,
) -> str:
    """Asks a human to approve an order."""
    response = tool_context.interrupt(
        "approval",
        reason=f"Approve order {order_id}?",
    )
    return "Order approved" if response == "approved" else "Order rejected"
```

Supply this tool through `StrandsAgentSpec.tools`. This example
reports the decision; it does not place an order.

Agent-level native Strands hooks cannot currently be configured
through `StrandsAgentSpec`.

Concurrent resume coordination across workers is not guaranteed
by this adapter.

## Realtime voice

With `execution.mode: realtime`, a Strands agent holds a live voice
conversation through the SDK's own `BidiAgent`. Strands runs the tools;
OAK carries the audio. Install the realtime extra, here with LiveKit
as the voice transport:

```bash
uv add "agentkernel[api,livekit,strands-realtime]"
```

Return a realtime model from `model_factory`. The rest of the
`StrandsAgentSpec` stays the same:

```python
import os

from strands.bidi.models import GoogleGeminiLiveModel

general = StrandsAgentSpec(
    name="general",
    description="Agent for general and weather questions",
    model_factory=lambda: GoogleGeminiLiveModel(
        model_id="gemini-3.1-flash-live-preview",
        client_args={"api_key": os.environ["GEMINI_API_KEY"]},
    ),
    system_prompt="Give short and direct answers.",
    tools=StrandsToolBuilder.bind([get_weather]),
)
```

The `strands-realtime` extra supports Gemini Live and Amazon Nova
Sonic (`BedrockNovaSonicModel`). It does not include OpenAI Realtime.

- The factory must return a new model for each call. OAK rejects a
  model instance that is reused.
- The model must use mono PCM audio.
- A realtime model works only in `realtime` mode, and a text model
  only in the other modes.
- `invocation_state` is the only run option supported on a call. Any
  other option, including `structured_output_model`, stops the call
  from connecting.
- The session's framework context is not available on a call.
- A call has one agent. Handoffs between agents are not supported.
- A tool that calls `interrupt()` ends the call with an error, because
  a live call cannot wait for a human decision.
- A call cannot start while the agent has a paused run in the session.

The conversation is saved to the OAK session, and a later call in the
same session continues it. An `authorization` block also applies to
tool calls made during a call. With tracing enabled, each call is one
`Agent Kernel Strands realtime` span.

See [LiveKit Voice](../integrations/livekit.md) for the transport and
[examples/api/livekit-voice/strands/in_memory](https://github.com/open-agent-kernel/agent-kernel/tree/develop/examples/api/livekit-voice/strands/in_memory)
for a complete example.

## Access-Gate Authorization

When an `authorization` block is configured, the adapter enforces
OAK's per-run tool permissions during normal execution and resume,
including streaming.

Without an `authorization` block, OAK access-gate filtering and
execution-time permission checks are not applied.

Before each model call, the adapter filters tool definitions using
the current permissions. Denied application tools are omitted from
the definitions sent to the model.

Permissions are also checked before tool execution. Denied calls
return the refusal reason as a tool error result without executing
the tool. A response to an interruption does not override current
tool permissions.

The SDK's internal structured-output validator is excluded from
application tool permissions.

Filtering does not remove tool names or results already present
in conversation history.

## Tracing

The Strands integration supports OAK tracing through Langfuse,
Logfire, OpenLLMetry and CloudWatch.

Install the extra for the selected provider. For example:

```bash
uv add "agentkernel[strands,langfuse]"
```

The other provider extras are `logfire`, `openllmetry` and `cloudwatch`.
Configure the credentials required by your tracing provider.

Enable tracing using the standard OAK configuration:

```yaml
trace:
  enabled: true
  type: langfuse
```

Normal execution, streaming execution and human-in-the-loop resume
create an `Agent Kernel Strands` parent span. Native Strands agent,
execution-cycle, model and tool spans appear beneath it.

For Langfuse, executions using the same OAK session ID are grouped
under the same session. A paused execution and its resume each
create a separate parent span. Whether these start separate traces
depends on the active tracing context.

## Current Limitations

The current integration does not support:

- Attachment input through HTTP, HTTPS or S3 URLs.
- Dedicated tool-call, tool-result and reasoning stream events.
- Automatic tool approval through `needs_approval=True`.
- Native MCP tool-provider registration.
- Audio and video attachments. For live voice, see [Realtime voice](#realtime-voice).
- OpenAI Realtime models and agent handoffs in realtime voice.
