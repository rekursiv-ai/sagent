from pydantic import BaseModel

class AgentContext(BaseModel):
    n_input_tokens: int | None
    n_cache_tokens: int | None
    n_output_tokens: int | None
    cost_usd: float | None
    def __init__(
        self,
        *,
        n_input_tokens: int | None = None,
        n_cache_tokens: int | None = None,
        n_output_tokens: int | None = None,
        cost_usd: float | None = None,
    ) -> None: ...
    def is_empty(self) -> bool: ...
