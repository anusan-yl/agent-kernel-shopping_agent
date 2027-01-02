from agentkernel.api import RESTAPI
from agentkernel.strands import StrandsAgentSpec, StrandsModule
from strands.models.openai import OpenAIModel

MODEL = "gpt-6-luna"

storyteller_agent = StrandsAgentSpec(
    name="storyteller",
    description="Agent that writes short stories, token-streamed to the client",
    model_factory=lambda: OpenAIModel(model_id=MODEL),
    system_prompt="You are a storyteller. Write a short story of four to six sentences about the topic the user "
    "gives you.",
)

StrandsModule([storyteller_agent])

if __name__ == "__main__":
    RESTAPI.run()
