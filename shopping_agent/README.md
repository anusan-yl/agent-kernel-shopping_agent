# Shopping Agent

An Agent Kernel shopping assistant for a Sri Lankan online store. It helps customers find
products, manage a session-based shopping cart, and prepare demo orders with an explicit
confirmation step.

## What it can do

- List and search the product catalog, show product details, list categories, and find products
  within a category and budget.
- Add products to a cart by product ID, view the cart and its total, remove items, or clear the cart.
- Check product existence, positive quantities, and available stock when adding items.
- Hand product discovery and recommendation requests to a product specialist, and order questions
  to an order specialist.
- Prepare an order summary with the customer's name, address, and phone number. The customer must
  explicitly confirm before the demo order is created.
- Reject empty text requests and add a closing message to text responses through hooks.

Prices are in Sri Lankan rupees (LKR). The assistant is instructed not to invent product details or
claim an operation succeeded unless the relevant tool reports success.

## How it is structured

- `src/shopping_agent/app/agents.py` configures the main assistant, its tools, instructions, and
  specialist handoffs.
- `src/shopping_agent/app/product_agent.py` and `src/shopping_agent/app/order_agent.py` define the
  product and order specialists.
- `src/shopping_agent/app/data.py` contains the sample product catalog.
  `src/shopping_agent/app/tools.py` implements product lookup, recommendations, stock checks, and
  cart operations.
- `src/shopping_agent/app/cart.py` stores cart contents as product IDs and quantities. The cart is
  saved in the current Agent Kernel session.
- `src/shopping_agent/app/order_tools.py` prepares and confirms demo orders. It checks the cart and
  stock again before creating an order ID, then clears the cart.
- `src/shopping_agent/app/hooks.py` contains the empty-request check and response footer.

## Run the interactive CLI

Requirements: Python 3.12 or newer, `uv`, and an OpenAI API key.

From this directory:

```bash
uv sync
export OPENAI_API_KEY="your-api-key"
uv run shopping-agent
```

The model defaults to `gpt-4.1-mini`. Set `OPENAI_MODEL` to use a different model.

The checked-in `config.yaml` selects AWS-backed services, including SQS, DynamoDB, and AWS SSM.
Configure those services and credentials before running with this configuration. For a local-only
setup, use a configuration with local session and queue backends.

## Agent runners

- `agent_runner.py` starts the Agent Kernel pipeline runner. The queues and response store must be
  configured and available.
- `lambda_agent_runner.py` exposes `ServerlessAgentRunner.handle` as the Lambda handler and
  registers the shopping, product, and order agents with the shopping hooks. The
  `deployment_serverless/` directory contains the serverless deployment assets.

## Tests

Run the shopping-agent tests from this directory:

```bash
uv run --with pytest pytest tests/
```

## Current demo limitations

The catalog is a hard-coded sample in `src/shopping_agent/app/data.py`; product search and stock
checks do not use a live commerce database or inventory service. Checkout creates a demo order
only—it does not charge customers or submit an order to a real store.
