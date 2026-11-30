import os
from dotenv import load_dotenv

load_dotenv()

from agentkernel.pipeline import AgentRunner
from shopping_agent.main import register_agents


def main():

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set.")

    register_agents()

    print("Starting Shopping Agent Runner...")

    AgentRunner.run()


if __name__ == "__main__":
    main()
