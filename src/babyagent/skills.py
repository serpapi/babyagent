import json
import logging
from dataclasses import dataclass
from pathlib import Path

from babyagent.tools import ToolDefinition

logger = logging.getLogger(__name__)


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


@dataclass(frozen=True)
class SkillFile:
    """Resolved skill metadata and file path.

    Attributes:
        name: Skill name read from ``SKILL.md`` or the declared skill.
        description: Skill description read from ``SKILL.md`` or the declared skill.
        path: Exact ``SKILL.md`` path the model may pass to ``get_skill``.
    """

    name: str
    description: str
    path: str


def load_skill_files(skills: list[Skill]) -> list[SkillFile]:
    """Read skill folders and return skill metadata.

    Args:
        skills: Skill folders declared on the agent.

    Returns:
        Resolved skill metadata for the system prompt and ``get_skill`` tool.
    """
    skill_files = []
    for skill in skills:
        skill_file_path = (Path(skill.path).expanduser().resolve() / "SKILL.md")
        skill_text = skill_file_path.read_text()
        metadata = _read_skill_frontmatter(skill_text)
        skill_file = SkillFile(
            name=metadata.get("name", skill.name),
            description=metadata.get("description", skill.description),
            path=str(skill_file_path),
        )
        logger.debug(
            "skills.discovered name=%s path=%s description=%s",
            skill_file.name,
            skill_file.path,
            skill_file.description,
        )
        skill_files.append(skill_file)
    return skill_files


def append_skill_prompt(
    system_prompt: str | None,
    skill_files: list[SkillFile],
) -> str:
    """Append skill discovery instructions to a system prompt.

    Args:
        system_prompt: Existing system prompt, if any.
        skill_files: Skills available through ``get_skill``.

    Returns:
        System prompt with available skill names, descriptions, and exact paths.
    """
    lines = []
    if system_prompt:
        lines.append(system_prompt)
        lines.append("")

    lines.append("Available skills:")
    for skill_file in skill_files:
        lines.extend(
            [
                f"- {skill_file.name}",
                f"  Description: {skill_file.description}",
                f"  Path: {skill_file.path}",
            ]
        )

    lines.extend(
        [
            "",
            "When a user task matches a skill, call get_skill with the exact Path "
            "shown above before using that skill.",
            "Only call get_skill with one of the exact Path values listed above.",
        ]
    )
    return "\n".join(lines)


def build_get_skill_tool(skill_files: list[SkillFile]) -> ToolDefinition:
    """Build the internal ``get_skill`` tool.

    Args:
        skill_files: Skills that may be read by exact path.

    Returns:
        Tool definition that reads only the listed ``SKILL.md`` files.
    """
    allowed_paths = {skill_file.path for skill_file in skill_files}

    def get_skill(path: str) -> str:
        """Read an allowed skill file by exact path."""
        if path not in allowed_paths:
            return json.dumps({"error": f"Unknown skill path: {path}"})

        logger.debug("skills.read path=%s", path)
        return Path(path).read_text()

    return ToolDefinition(
        name="get_skill",
        description="Read one available skill file by its exact path.",
        function=get_skill,
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
    )


def _read_skill_frontmatter(text: str) -> dict[str, str]:
    """Read simple YAML frontmatter fields from a skill file.

    Args:
        text: Full ``SKILL.md`` text.

    Returns:
        Parsed ``name`` and ``description`` fields when present.
    """
    if not text.startswith("---\n"):
        return {}

    frontmatter = text.split("---", 2)[1]
    metadata = {}
    lines = frontmatter.splitlines()
    index = 0

    while index < len(lines):
        line = lines[index]
        if line.startswith("name:"):
            metadata["name"] = line.split(":", 1)[1].strip()

        if line.startswith("description:"):
            value = line.split(":", 1)[1].strip()
            if value in {">", ">-", "|", "|-"}:
                description_lines = []
                index += 1
                while index < len(lines) and lines[index].startswith(" "):
                    description_lines.append(lines[index].strip())
                    index += 1
                metadata["description"] = " ".join(description_lines)
                continue

            metadata["description"] = value

        index += 1

    return metadata
