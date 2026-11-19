import os
from dotenv import load_dotenv

from agentkernel.cli import CLI
from agentkernel.core import Runtime
from agentkernel.openai import OpenAIModule

from app.agents import shopping_agent
from app.product_agent import product_agent
from app.order_agent import order_agent

load_dotenv()


def main():
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set in the environment variables.")
    # Register the shopping agent with the OpenAI module
    module = OpenAIModule([shopping_agent, product_agent, order_agent])

    runtime = Runtime.current()

    agents = ["shopping_assistant", "product_agent", "order_agent"]

    for name in agents:
        agent = runtime.agents().get(name)
        if agent is None:
            raise RuntimeError(f"Agent '{name}' is not registered.")
        print(f"Agent '{name}' is registered and ready to use.")

    # Start the CLI for interacting with the agent
    CLI.main()


if __name__ == "__main__":
    main()
