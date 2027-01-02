import logging

from agentkernel.cli import CLI
from agentkernel.core import AgentReplyText, PostHook, PreHook, ToolContext
from agentkernel.strands import StrandsAgentSpec, StrandsModule, StrandsToolBuilder
from strands import tool
from strands.models.openai import OpenAIModel
from strands.types.tools import ToolContext as StrandsToolContext

logger = logging.getLogger("ak.example.strands_context")

MODEL = "gpt-6-luna"

CART_PREFIX = "Current cart:"


# TOOL 1: a native Strands tool. The framework context arrives in the run's invocation_state.
@tool(context=True)
def add_to_cart(item: str, tool_context: StrandsToolContext) -> str:
    """Add a grocery item to the shopping cart.

    Args:
        item: The grocery item to add to the cart.
    """
    cart = tool_context.invocation_state["framework_context"]["cart"]
    cart.append(item)
    logger.debug("cart is now %s", cart)
    return f"Added '{item}'. The cart now has {len(cart)} item(s)."


# TOOL 2: a plain function bound by Open Agent Kernel. It reaches the same object through ToolContext.
def view_cart() -> str:
    """Return the current contents of the shopping cart."""
    cart = ToolContext.get().framework_context["cart"]
    if not cart:
        return "The cart is empty."
    return "The cart contains: " + ", ".join(cart)


class SeedCartContextPreHook(PreHook):
    """Seed an empty cart on the first turn so the tools have a dict to populate."""

    async def on_run(self, session, agent, requests):
        if session is not None and session.get_framework_context() is None:
            session.set_framework_context({"cart": []})
        return requests

    def name(self) -> str:
        return "seed_cart_context"


class AppendCartPostHook(PostHook):
    """Append the current cart to every reply, read from the session after the run wrote it back."""

    async def on_run(self, session, requests, agent, agent_reply):
        if session is None or not isinstance(agent_reply, AgentReplyText):
            return agent_reply
        cart = (session.get_framework_context() or {}).get("cart", [])
        agent_reply.response = f"{agent_reply.response}\n\n{CART_PREFIX} {', '.join(cart) or '(empty)'}"
        return agent_reply

    def name(self) -> str:
        return "append_cart"


shopping_agent = StrandsAgentSpec(
    name="shopping",
    description="Grocery shopping assistant that keeps a cart across turns",
    model_factory=lambda: OpenAIModel(model_id=MODEL),
    system_prompt="You are a grocery shopping assistant. Use the add_to_cart tool whenever the user wants to add an "
    "item and the view_cart tool whenever they ask what is in their cart. Keep answers short.",
    tools=[add_to_cart, *StrandsToolBuilder.bind([view_cart])],
)

StrandsModule([shopping_agent]).pre_hook(shopping_agent, [SeedCartContextPreHook()]).post_hook(
    shopping_agent, [AppendCartPostHook()]
)

if __name__ == "__main__":
    CLI.main()
