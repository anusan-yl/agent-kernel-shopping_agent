# Open Agent Kernel running Strands Agents

This example runs a Strands agent through the Open Agent Kernel CLI.
The agent answers general and math questions and uses a tool for weather
questions.

The weather tool returns example data; it does not call a weather service.

## Model provider

This demo uses Amazon Bedrock.

Configure AWS credentials and a region using your normal AWS configuration.
The credentials must have permission to invoke the selected model.

Configure your AWS region and a Bedrock model ID or inference profile ID
available to your account:

```bash
export AWS_DEFAULT_REGION="<your-aws-region>"
export STRANDS_MODEL_ID="<your-bedrock-model-or-inference-profile-id>"
```

The selected model must support tool calling through the Bedrock
Converse API.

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

With the same AWS credentials and model configuration:

```bash
uv run --no-sync pytest -s
```

These tests call Amazon Bedrock and may incur model usage charges.

## Session behavior

OAK creates a fresh native Strands agent for each execution and restores
its conversation snapshot from the OAK session. Follow-up requests in
the same session retain the conversation.