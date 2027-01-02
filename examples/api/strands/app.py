from agentkernel.api import RESTAPI
from agentkernel.strands import StrandsAgentSpec, StrandsModule, StrandsToolBuilder

from strands.models.openai import OpenAIModel
from tool import fetch_customer_activity

MODEL = "gpt-6-luna"


def create_model() -> OpenAIModel:
    """Build the model. Open Agent Kernel calls this for every run, never at registration."""
    return OpenAIModel(model_id=MODEL)


general_agent = StrandsAgentSpec(
    name="general",
    description="Agent for general questions, images and documents",
    model_factory=create_model,
    system_prompt="You answer general questions and questions about attached images and documents. "
    "Give short and direct answers.",
)

support_agent = StrandsAgentSpec(
    name="support",
    description="Banking support agent that looks up recent customer activity",
    model_factory=create_model,
    system_prompt="You are a banking support agent. When a customer gives their name, call fetch_customer_activity "
    "and answer only from the activities it returns, including the amounts. Give short and direct answers.",
    tools=StrandsToolBuilder.bind([fetch_customer_activity]),
)

StrandsModule([general_agent, support_agent])

if __name__ == "__main__":
    RESTAPI.run()
