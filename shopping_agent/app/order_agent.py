from agents import Agent
from agentkernel.openai import OpenAIToolBuilder
from app.order_tools import prepare_checkout, confirm_checkout

order_agent = Agent(
    name="order_agent",
    handoff_description="Handles checkout and orders.",
    instructions="""
You are an order assistant.

1. When a customer requests checkout,
   collect name, address and phone number.

2. Call prepare_checkout with these details.

3. Show the order summary and ask for confirmation.

4. Only when the customer explicitly confirms
   the displayed order, call confirm_checkout.

5. Never claim an order was created
   unless the tool confirms success.

6. These are demo orders, not real purchases.
""",
    tools=OpenAIToolBuilder.bind([prepare_checkout, confirm_checkout]),
)
