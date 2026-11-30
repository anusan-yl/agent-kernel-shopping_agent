from dotenv import load_dotenv

load_dotenv(".env")

from agentkernel.api import RESTAPI
from agentkernel.openai import OpenAIModule

from shopping_agent.app.product_agent import product_agent

# Register product agent with Agent Kernel
OpenAIModule([product_agent])


if __name__ == "__main__":
    RESTAPI.run()
