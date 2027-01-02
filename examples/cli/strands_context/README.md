# Open Agent Kernel per-run context with Strands Agents

This example carries a shopping cart across turns in the `framework_context` of an Open Agent Kernel (OAK) session.
Each turn creates a fresh Strands agent, and the cart is still there.

- `SeedCartContextPreHook` stores `{"cart": []}` on the first turn.
- `add_to_cart` is a native Strands tool. It changes the cart in
  `tool_context.invocation_state["framework_context"]`.
- `view_cart` is a plain function bound with `StrandsToolBuilder`. It reads the same object from
  `ToolContext.get().framework_context`, so it does not depend on Strands.
- `AppendCartPostHook` adds a `Current cart:` line to every reply, read from the session.

## Run

Requires an OpenAI API key:

```bash
export OPENAI_API_KEY="your-api-key"
./build.sh
uv run --no-sync python demo.py
```

Until a release containing the Strands integration is published, build against a local wheel instead:

```bash
(cd ../../../ak-py && uv build)
./build.sh local
```

## Example session

```
(shopping) >> Add milk to my cart.
Added milk to your cart.

Current cart: milk
(shopping) >> Add eggs as well.
Added eggs to your cart.

Current cart: milk, eggs
```

## What to know

- Seed the context before the first run. Without it, tools have no `framework_context` to use.
- Inside a tool, change the context object, not the session. OAK writes the object back after a successful run.
- Write-back merges top-level keys, so deleting a top-level key in a tool does not remove it. Set it to an empty value.
- Values must be picklable.

## Tests

```bash
uv run --no-sync pytest -s
```

These tests call OpenAI and may incur model usage charges.
