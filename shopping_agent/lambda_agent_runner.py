from agentkernel.aws import ServerlessAgentRunner
from agentkernel.openai import OpenAIModule
from agentkernel.secret import SecretManager

from agents import set_default_openai_key

set_default_openai_key(SecretManager.current().get("OPENAI_API_KEY"))

from shopping_agent.app.agents import shopping_agent
from shopping_agent.app.product_agent import product_agent
from shopping_agent.app.order_agent import order_agent

from shopping_agent.app.hooks import ShoppingPreHook, ShoppingPostHook

OpenAIModule([shopping_agent, product_agent, order_agent]).pre_hook(
    shopping_agent, [ShoppingPreHook()]
).post_hook(shopping_agent, [ShoppingPostHook()])


handler = ServerlessAgentRunner.handle
