# Open Agent Kernel running Strands Agents

This example runs a Strands agent through the Open Agent Kernel CLI.
The agent answers general and math questions and uses a tool for weather
questions.

The weather tool returns example data; it does not call a weather service.

## Model provider

This demo uses OpenAI through the native Strands OpenAI model provider.

Configure your OpenAI API key:

```bash
export OPENAI_API_KEY="your-api-key"
```

The demo uses `gpt-6-luna`, consistent with the other CLI framework examples.

## Running

From this example directory, install dependencies:

```bash
./build.sh
```

For development against a locally built Agent Kernel wheel:

```bash
./build.sh local
```

Until a release containing the Strands integration is published, use
the local build.

Run the CLI using the synchronized environment:

```bash
uv run --no-sync python demo.py
```

Example questions:

- What is 15 multiplied by 12?
- What is the weather in Tokyo?

## Tests

With the OpenAI API key configured:

```bash
uv run --no-sync pytest -s
```

These tests call OpenAI and may incur model usage charges.

## Session behavior

OAK creates a fresh native Strands agent for each execution and restores
its conversation snapshot from the OAK session. Follow-up requests in
the same session retain the conversation.