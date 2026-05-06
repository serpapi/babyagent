from abc import ABC, abstractmethod

from babyagent.dataclasses import Message, ModelResponse


class ModelBase(ABC):
    @abstractmethod
    def send(
        self,
        messages: list[Message],
        system_prompt: str | None = None,
    ) -> ModelResponse:
        raise NotImplementedError
