from pathlib import Path
from string import Template

from memorch.contract import CriticAxis


def render_prompt(name: str, **values: str) -> str:
    text = Path(__file__).with_name(f"{name}.md").read_text(encoding="utf-8")
    return Template(text).safe_substitute(values)


def load_axis_guidance(axis: CriticAxis) -> str:
    path = Path(__file__).parent / "axes" / f"{axis.value}.md"
    return path.read_text(encoding="utf-8").strip()
