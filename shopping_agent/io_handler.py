from dotenv import load_dotenv

load_dotenv()

from agentkernel.pipeline import IOHandler
from shopping_agent.main import register_agents


def main():

    register_agents()

    print("Starting Shopping Agent IO Handler...")

    IOHandler.run()


if __name__ == "__main__":
    main()
