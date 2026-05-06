from babyagent.dataclasses import AssistantMessage, Message, ModelResponse, UserMessage
from babyagent.model import ModelBase


class Agent:
    def __init__(self, model: ModelBase, system_prompt: str | None = None):
        self.model = model
        self.system_prompt = system_prompt
        self.messages: list[Message] = []

    def send(self, message: str) -> ModelResponse:
        user_message = UserMessage(content=message)
        self.messages.append(user_message)

        response = self.model.send(
            messages=self.messages,
            system_prompt=self.system_prompt,
        )
        assistant_message = AssistantMessage(content=response.text)
        self.messages.append(assistant_message)

        return response
