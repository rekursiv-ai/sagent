from pydantic import BaseModel

class AgentCapabilities(BaseModel):
    base_url: bool
    atif: bool
    resume: bool
    load_native_trajectory: bool
    load_atif_trajectory: bool
    handoff: bool
    native_config: bool
    native_web_tools: bool
    reasoning_effort: bool
    windows: bool
    skills: bool
    mcp_servers: bool
    mcp_http_headers: bool
    def __init__(
        self,
        *,
        base_url: bool = ...,
        atif: bool = ...,
        resume: bool = ...,
        load_native_trajectory: bool = ...,
        load_atif_trajectory: bool = ...,
        handoff: bool = ...,
        native_config: bool = ...,
        native_web_tools: bool = ...,
        reasoning_effort: bool = ...,
        windows: bool = ...,
        skills: bool = ...,
        mcp_servers: bool = ...,
        mcp_http_headers: bool = ...,
    ) -> None: ...
