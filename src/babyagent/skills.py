from dataclasses import dataclass


@dataclass(frozen=True)
class Skill:
    """Local skill folder exposed to model providers.

    Attributes:
        name: Skill name exposed to the provider.
        description: Short natural-language description of the skill.
        path: Local path to the skill folder.
    """

    name: str
    description: str
    path: str

