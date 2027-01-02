"""A Strands tool call that pauses until a person approves or denies it."""

import logging

from agentkernel.api import RESTAPI
from agentkernel.strands import StrandsAgentSpec, StrandsModule
from strands import tool
from strands.models.openai import OpenAIModel
from strands.types.tools import ToolContext

logger = logging.getLogger(__name__)

MODEL = "gpt-6-luna"


@tool(context=True)
def issue_refund(order_id: str, tool_context: ToolContext) -> str:
    """Record a demo refund for an order after a person approves it.

    Args:
        order_id: The order to refund.
    """
    # The first call stops here and pauses the run. On resume Strands calls the tool again from the top and
    # interrupt() returns the decision, so keep every side effect below this line.
    decision = tool_context.interrupt("refund-approval", reason=f"Approve the refund of order {order_id}?")

    # The tool interprets the decision: Open Agent Kernel does not block a denied call for it.
    if decision != "approved":
        return f"The refund for {order_id} was denied. Nothing was recorded."

    # This example does not contact a payment service. The log makes execution visible.
    logger.warning("DEMO REFUND EXECUTED for %s", order_id)
    return f"Demo refund recorded for {order_id}. No money was moved."


support = StrandsAgentSpec(
    name="support",
    description="Handles demo refund requests with human approval",
    model_factory=lambda: OpenAIModel(model_id=MODEL),
    system_prompt="You handle demo refunds. When asked to refund an order, call issue_refund exactly once with the "
    "order ID, without asking for confirmation first. Then repeat what the tool reported, including the order ID. "
    "Do not claim a refund happened unless the tool confirms it.",
    # A native Strands tool goes in directly. StrandsToolBuilder.bind(needs_approval=True) is not supported.
    tools=[issue_refund],
)

StrandsModule([support])

if __name__ == "__main__":
    RESTAPI.run()
