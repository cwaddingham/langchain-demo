"""Graph construction for the LangGraph demo agent."""

from langgraph.graph import StateGraph, START, END
from demo_graph.state import AgentState
from demo_graph.nodes import llm_node, tool_node, answer_node, route_after_llm


def create_graph() -> StateGraph:
    """Create and compile the agent graph.
    
    Graph structure:
    - START -> llm_node
    - llm_node -> tool_node (if tool needed) OR answer_node (if no tool)
    - tool_node -> answer_node
    - answer_node -> END
    
    Returns:
        Compiled StateGraph ready for execution
    """
    # Create the graph with our state schema
    graph = StateGraph(AgentState)
    
    # Add nodes
    graph.add_node("llm_node", llm_node)
    graph.add_node("tool_node", tool_node)
    graph.add_node("answer_node", answer_node)
    
    # Define edges
    # Start at llm_node
    graph.add_edge(START, "llm_node")
    
    # llm_node conditionally routes to tool_node or answer_node
    graph.add_conditional_edges(
        "llm_node",
        route_after_llm,
        {
            "tool_node": "tool_node",
            "answer_node": "answer_node"
        }
    )
    
    # tool_node always goes to answer_node
    graph.add_edge("tool_node", "answer_node")
    
    # answer_node ends the graph
    graph.add_edge("answer_node", END)
    
    # Compile the graph
    return graph.compile()

