# Open Agent Kernel running Strands Agents on a REST API

This example serves two Strands agents through the Open Agent Kernel (OAK) REST API:

- `general` answers general questions, including questions about attached images and documents.
- `support` looks up a customer's recent banking activity with a bound Python tool. The data is sample data.

Strands agents registered together do not hand off to each other, so each request names the agent it wants in
`agent`.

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

## Try it

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"agent": "support", "session_id": "demo-1", "prompt": "I am Andy Dufresne. How much did I deposit?"}'
```

Send another request with the same `session_id` and `agent` to continue the conversation.

Upload a document or an image with the multipart endpoint:

```bash
curl -X POST http://localhost:8000/api/v1/chat-multipart \
  -F agent=general -F session_id=demo-2 \
  -F prompt="What is the new deadline in this file?" \
  -F "files=@test_pdf.pdf;type=application/pdf"
```

Use `-F "images=@test_image.jpeg;type=image/jpeg"` for an image. The JSON endpoint takes the same attachments as
base64 in `images` and `files`.

Attachments go to the model as native Strands content and stay in the session's conversation snapshot, so they add to
its size. To store them outside the session, enable OAK's
[multimodal support](https://openagentkernel.ai/docs/advanced/multimodal).

## Tests

```bash
uv run --no-sync pytest -s
```

These tests call OpenAI and may incur model usage charges.
