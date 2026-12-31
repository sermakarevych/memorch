"""Load and render flat Markdown prompt templates with ``$variable`` placeholders."""

from pathlib import Path
from string import Template


def render_prompt(name: str, **values: str) -> str:
    """Load ``<name>.md`` beside this module and substitute ``$variable`` placeholders.

    Uses ``string.Template.safe_substitute`` so any placeholder without a
    supplied value is left untouched instead of raising.
    """
    text = Path(__file__).with_name(f"{name}.md").read_text(encoding="utf-8")
    return Template(text).safe_substitute(values)
