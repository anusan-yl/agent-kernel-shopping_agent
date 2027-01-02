# Open Agent Kernel Realtime Voice (Strands In-Memory)

This example runs a Strands agent as a voice agent in a LiveKit room, using Open Agent Kernel's `realtime` execution
mode and the **Google Gemini Live API**. The LiveKit edge and the agent runner share one process, so it needs no
Docker or message broker.

## Run

You need a Gemini API key and a LiveKit project:

```bash
export GEMINI_API_KEY="..."
export AK_LIVEKIT__URL="wss://your-project.livekit.cloud"
export AK_LIVEKIT__API_KEY="..."
export AK_LIVEKIT__API_SECRET="..."

./build.sh
uv run --no-sync python server.py
```

Until a release containing the `strands-realtime` extra is published, build against a local wheel instead:

```bash
(cd ../../../../../ak-py && uv build)
./build.sh local
```

Point LiveKit's webhook at the server as the [parent README](../../README.md) describes, then join a room such as
`call_01` and speak. Ask about the weather to hear the agent use its tool. Each room is its own call.

There are no automated tests: checking this example needs a LiveKit room and a microphone.

## The model

`model_factory` must return a **new** realtime model for each call, because the model holds that call's connection.
Open Agent Kernel rejects one that is reused.

The `strands-realtime` extra supports Gemini Live and Amazon Nova Sonic. For Nova Sonic, return a
`BedrockNovaSonicModel` from `strands.bidi.models` and configure AWS credentials. OpenAI Realtime is not included in
the extra.
