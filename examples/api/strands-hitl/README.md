# Strands human approval example

This example pauses a Strands agent's tool call until a person approves or denies it over the Open Agent Kernel (OAK)
REST API. `issue_refund` is a demo tool: it logs when it runs and **does not move money**.

The tool is a native Strands tool that calls `tool_context.interrupt()`. `StrandsToolBuilder.bind()` does not support
`needs_approval=True`.

## Run

Requires an OpenAI API key:

```bash
export OPENAI_API_KEY="your-api-key"
./build.sh
uv run --no-sync python app.py
```

Until a release containing the Strands integration is published, build against a local wheel instead:

```bash
(cd ../../../ak-py && uv build)
./build.sh local
```

## Try an approval

```bash
curl -i http://localhost:8000/api/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"refund-1","agent":"support","prompt":"Refund order ORD-1001."}'
```

Expect **HTTP 202** with `status: "PAUSED"` and one interruption of kind `input_required`, whose `message` is the
question for the person. Copy its `id` into the decision:

```bash
curl -i http://localhost:8000/api/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"refund-1","agent":"support","resume":{"decisions":[{"id":"PASTE_INTERRUPTION_ID","status":"approved"}]}}'
```

The server logs `DEMO REFUND EXECUTED for ORD-1001` once. To try a denial, start with a new `session_id` and send
`"status":"denied"`. Nothing is logged.

## What to know before writing your own

- **The tool interprets the decision.** `interrupt()` returns the `status` the client sent. OAK does not block a denied
  call, so the tool must check the value, and this one goes ahead only on exactly `approved`.
- **The tool starts again from the top on resume.** Keep side effects after the `interrupt()` call, and make them
  idempotent: retrying a failed resume can repeat them.
- **A `message` sent with a `status` does not reach the tool.** To pass more than one value, send a `payload` without a
  `status`.
- **Pauses live in the session store.** This example keeps them in memory, so keep the process running between the two
  requests. Use a shared store such as Redis for restarts or several workers.

## Tests

```bash
uv run --no-sync pytest -s
```

These tests call OpenAI and may incur model usage charges.
