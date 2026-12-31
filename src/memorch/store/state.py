import re
from pathlib import Path

from pydantic import ValidationError

from memorch.contract import SessionPlanState

_UNSAFE_CHARS_RE = re.compile(r"[^A-Za-z0-9_.-]")


class FileStateStore:
    def __init__(self, state_dir: Path) -> None:
        self.state_dir = state_dir

    def save(self, state: SessionPlanState) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        target = self._path_for(state.session_id)
        tmp = target.parent / f".{target.name}.tmp"
        try:
            tmp.write_text(state.model_dump_json(), encoding="utf-8")
            tmp.replace(target)
        except OSError:
            _remove_file_if_present(tmp)
            raise

    def load(self, session_id: str) -> SessionPlanState | None:
        path = self._path_for(session_id)
        if not path.is_file():
            return None
        try:
            text = path.read_text(encoding="utf-8")
            return SessionPlanState.model_validate_json(text)
        except (OSError, ValidationError):
            return None

    def delete(self, session_id: str) -> None:
        self._path_for(session_id).unlink(missing_ok=True)

    def _path_for(self, session_id: str) -> Path:
        return self.state_dir / f"{sanitize_session_id(session_id)}.json"


def sanitize_session_id(session_id: str) -> str:
    return _UNSAFE_CHARS_RE.sub("_", session_id)


def _remove_file_if_present(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        return
