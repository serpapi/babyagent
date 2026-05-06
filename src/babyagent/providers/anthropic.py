from babyagent.dataclasses import Message, ModelResponse
from babyagent.model import ModelBase


class AnthropicModel(ModelBase):
    def __init__(
        self,
        model: str = "claude-haiku-4-5",
        api_key: str | None = None,
        max_tokens: int = 1024,
    ):
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise ImportError(
                "Anthropic support requires the optional dependency: "
                "install with `babyagent[anthropic]`."
            ) from exc

        client_kwargs = {}
        if api_key is not None:
            client_kwargs["api_key"] = api_key

        self.client = Anthropic(**client_kwargs)
        self.model = model
        self.max_tokens = max_tokens

    def send(
        self,
        messages: list[Message],
        system_prompt: str | None = None,
    ) -> ModelResponse:
        request = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [message.model_dump() for message in messages],
        }
        if system_prompt is not None:
            request["system"] = system_prompt

        message = self.client.messages.create(**request)

        return ModelResponse(text=message.content[0].text)
