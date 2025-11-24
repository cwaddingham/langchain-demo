"""State definition for the LangGraph demo agent."""

from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State object for the agent graph.
    
    Attributes:
        messages: List of LangChain-style messages (user, assistant, tool)
        tool_result: Optional result from tool execution (string or dict)
    """
    messages: Annotated[list, add_messages]
    tool_result: str | dict | None

