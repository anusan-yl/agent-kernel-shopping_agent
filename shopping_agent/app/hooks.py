from agentkernel import PreHook, PostHook
from agentkernel.core.model import AgentRequestText, AgentReplyText


class ShoppingPreHook(PreHook):

    async def on_run(self, session, agent, requests):

        print("Pre-hook executed")

        for request in requests:
            if isinstance(request, AgentRequestText):

                prompt = request.prompt.strip()

                if not prompt or prompt in ('""', "''"):
                    return AgentReplyText(response="Please enter a valid request.")
        return requests

    def name(self):
        return "ShoppingPreHook"


class ShoppingPostHook(PostHook):

    async def on_run(self, session, requests, agent, agent_reply):

        print("Post-hook executed")
        if isinstance(agent_reply, AgentReplyText):

            response = agent_reply.response

            response += "\nThank you for shopping with us!"

            return agent_reply.model_copy(update={"response": response})

        return agent_reply

    def name(self):
        return "ShoppingPostHook"
