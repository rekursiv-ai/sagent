from abc import ABC

from pydantic import BaseModel

class ExecResult(BaseModel):
    stdout: str | None
    stderr: str | None
    return_code: int
    def __init__(
        self,
        *,
        return_code: int,
        stdout: str | None = None,
        stderr: str | None = None,
    ) -> None: ...

class BaseEnvironment(ABC):
    session_id: str
    default_user: str | int | None
    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult: ...
