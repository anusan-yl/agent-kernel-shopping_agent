import logging
import os

from agentkernel.cli import CLI
from agentkernel.core import ToolContext
from agentkernel.strands import StrandsAgentSpec, StrandsModule, StrandsToolBuilder

from strands.models import BedrockModel


def get_weather(city: str) -> str:
    """Returns the weather for a given city (example stub)."""
    logger = logging.getLogger(__name__)
    logger.debug("Session ID: %s", ToolContext.get().session.id)

    if city.casefold() == "tokyo":
        return "The weather in Tokyo is sunny."

    return f"Cannot find weather for {city}."


def create_model() -> BedrockModel:
    return BedrockModel(model_id=os.environ["STRANDS_MODEL_ID"])


general_agent = StrandsAgentSpec(
    name="general",
    description="Agent for general, math and weather questions",
    model_factory=create_model,
    system_prompt=(
        "Answer general and math questions briefly and directly. "
        "Use the get_weather tool for every weather question. "
        "Return the tool's weather response exactly, without extra explanation."
    ),
    tools=StrandsToolBuilder.bind([get_weather]),
)

StrandsModule([general_agent])

if __name__ == "__main__":
    CLI.main()
