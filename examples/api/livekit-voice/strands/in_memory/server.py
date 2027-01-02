import logging
import os

from agentkernel.integration.adapter import EdgeLifecycleRESTRequestHandler
from agentkernel.integration.livekit import LiveKitLifecycleAdapter
from agentkernel.pipeline import IOHandler
from agentkernel.strands import StrandsAgentSpec, StrandsModule, StrandsToolBuilder
from strands.bidi.models import GoogleGeminiLiveModel

logging.basicConfig(level=logging.INFO)

MODEL = "gemini-3.1-flash-live-preview"


def get_weather(location: str) -> str:
    """Get the current weather in a given location."""
    return f"The weather in {location} is sunny and 75 degrees."


def create_model() -> GoogleGeminiLiveModel:
    """Build a new model for each call: a realtime model holds the call's connection and cannot be shared."""
    return GoogleGeminiLiveModel(model_id=MODEL, client_args={"api_key": os.environ["GEMINI_API_KEY"]})


general_agent = StrandsAgentSpec(
    name="general",
    description="Agent for general questions",
    model_factory=create_model,
    system_prompt="You provide assistance with general queries. Give short and direct answers.",
    tools=StrandsToolBuilder.bind([get_weather]),
)

StrandsModule([general_agent])


if __name__ == "__main__":
    IOHandler.run(handlers=[EdgeLifecycleRESTRequestHandler(LiveKitLifecycleAdapter())])
