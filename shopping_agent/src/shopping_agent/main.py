import os
from dotenv import load_dotenv

load_dotenv()

from agentkernel.cli import CLI
from agentkernel.core import Runtime
from agentkernel.openai import OpenAIModule

from .app.agents import shopping_agent
from .app.product_agent import product_agent
from .app.order_agent import order_agent
from .app.hooks import ShoppingPreHook, ShoppingPostHook


def register_agents():

    OpenAIModule([shopping_agent, product_agent, order_agent]).pre_hook(
        shopping_agent, [ShoppingPreHook()]
    ).post_hook(shopping_agent, [ShoppingPostHook()])

    runtime = Runtime.current()

    for name in ["shopping_assistant", "product_agent", "order_agent"]:
        agent = runtime.agents().get(name)

        if agent is None:
            raise RuntimeError(f"Agent '{name}' is not registered.")

        print(f"Agent '{name}' is registered.")

    return runtime


def main():

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set.")

    register_agents()

    CLI.main()


if __name__ == "__main__":
    main()
