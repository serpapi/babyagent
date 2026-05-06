from babyagent.dataclasses import Message, ModelResponse
from babyagent.model import ModelBase


class OpenAIModel(ModelBase):
    def __init__(self, model: str = "gpt-5-mini", api_key: str | None = None):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "OpenAI support requires the optional dependency: "
                "install with `babyagent[openai]`."
            ) from exc

        client_kwargs = {}
        if api_key is not None:
            client_kwargs["api_key"] = api_key

        self.client = OpenAI(**client_kwargs)
        self.model = model

    def send(
        self,
        messages: list[Message],
        system_prompt: str | None = None,
    ) -> ModelResponse:
        input_messages = [message.model_dump() for message in messages]
        if system_prompt is not None:
            input_messages = [
                {"role": "system", "content": system_prompt},
                *input_messages,
            ]

        response = self.client.responses.create(
            model=self.model,
            input=input_messages,
        )

        return ModelResponse(text=response.output_text)
