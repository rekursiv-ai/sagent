from pydantic import BaseModel

class AgentOptions(BaseModel):
    base_url: str | None
    disable_web_search: bool
    reasoning_effort: str | None
