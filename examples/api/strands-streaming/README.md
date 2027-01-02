# Open Agent Kernel streaming Strands Agents over SSE

This example streams a Strands agent's reply as the model produces it. With `execution.mode: rest_streaming` in
`config.yaml`, `POST /api/v1/chat` on the Open Agent Kernel (OAK) REST API returns Server-Sent Events instead of one
JSON body.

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

## Stream a response

```bash
curl -N -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a robot learning to paint", "session_id": "demo-1"}'
```

Each frame is JSON on an SSE `data:` line:

```
data: {"event": {"type": "message_start", "message_id": "a1b2c3", "role": "assistant"}, "done": false, "session_id": "demo-1"}
data: {"delta": "Once", "event": {"type": "text_delta", "message_id": "a1b2c3", "content": "Once"}, "done": false, "session_id": "demo-1"}
...
data: {"event": {"type": "message_end", "message_id": "a1b2c3"}, "done": false, "session_id": "demo-1"}
data: {"done": true, "session_id": "demo-1"}
```

Only `text_delta` frames carry `delta`, so build the reply from the frames that have that key.

## Limits

- The Strands adapter streams text. It does not emit tool-call, tool-result or reasoning events.
- With `structured_output_model` set, the result arrives as one JSON text message at the end.

## Tests

```bash
uv run --no-sync pytest -s
```

These tests call OpenAI and may incur model usage charges.
