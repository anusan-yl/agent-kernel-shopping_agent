from agents import Agent

order_agent = Agent(
    name="order_agent",
    handoff_description="Specialist for explaining checkout and order related requests.",
    instructions="""
You are an order assistant.
Help customers to understand checkout.
Do not claim an order has been placed. Do not invent payment or delivery status.Actuall checkout tools are not yet available """,
)
