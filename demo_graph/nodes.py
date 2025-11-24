"""Node implementations for the LangGraph demo agent."""

import logging
from datetime import datetime
from typing import Literal, Optional
import numpy as np
from demo_graph.state import AgentState
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from demo_graph.mock_embeddings import MockEmbeddings

logger = logging.getLogger(__name__)


# Hard-coded facts for the lookup tool
FACTS_DB = {
    "sacramento": "Sacramento is the capital of California, founded in 1849.",
    "python": "Python is a high-level programming language created by Guido van Rossum.",
    "langgraph": "LangGraph is a framework for building stateful, multi-actor applications with LLMs.",
}

# Precomputed embeddings for tool capabilities (computed once, cached)
# These represent the semantic meaning of questions each tool can answer
_TOOL_CAPABILITY_EMBEDDINGS: Optional[dict[str, np.ndarray]] = None
_EMBEDDINGS_MODEL: Optional[OpenAIEmbeddings] = None
_USE_MOCK_EMBEDDINGS: bool = False
_SIMULATE_ERROR: bool = False

# Semantic descriptions of what each tool can handle
TOOL_CAPABILITIES = {
    "get_time": [
        "What time is it?",
        "What's the current time?",
        "Tell me the time",
        "What time is it now?",
        "Current time please",
        "Time check",
    ],
    "lookup_fact": [
        "What is Sacramento?",
        "Tell me about Python",
        "What is LangGraph?",
        "Look up information about",
        "Find facts about",
        "What do you know about",
    ],
    "no_tool": [
        "How are you?",
        "What's the weather like?",
        "Tell me a joke",
        "General conversation",
    ],
}


def set_mock_mode(use_mock: bool = True, simulate_error: bool = False):
    """Set whether to use mock embeddings and/or simulate errors.
    
    Args:
        use_mock: If True, use mock embeddings instead of API calls
        simulate_error: If True, simulate an error when embeddings are called
    """
    logger.v1("set_mock_mode() called")
    global _USE_MOCK_EMBEDDINGS, _SIMULATE_ERROR, _EMBEDDINGS_MODEL, _TOOL_CAPABILITY_EMBEDDINGS
    
    logger.v3(f"Setting globals: _USE_MOCK_EMBEDDINGS={use_mock}, _SIMULATE_ERROR={simulate_error}")
    _USE_MOCK_EMBEDDINGS = use_mock
    _SIMULATE_ERROR = simulate_error
    
    logger.v2("Resetting cached models/embeddings")
    # Reset cached models/embeddings when switching modes
    _EMBEDDINGS_MODEL = None
    _TOOL_CAPABILITY_EMBEDDINGS = None
    logger.v3("Globals reset complete")


def _get_embeddings_model():
    """Lazy initialization of embeddings model (real or mock)."""
    logger.v1("_get_embeddings_model() called")
    global _EMBEDDINGS_MODEL
    
    logger.v2(f"Checking if _EMBEDDINGS_MODEL is None: {_EMBEDDINGS_MODEL is None}")
    if _EMBEDDINGS_MODEL is None:
        logger.v2(f"Initializing embeddings model, _USE_MOCK_EMBEDDINGS={_USE_MOCK_EMBEDDINGS}")
        if _USE_MOCK_EMBEDDINGS:
            logger.v3("Creating MockEmbeddings instance")
            _EMBEDDINGS_MODEL = MockEmbeddings()
        else:
            logger.v3("Creating OpenAIEmbeddings instance with model='text-embedding-3-small'")
            _EMBEDDINGS_MODEL = OpenAIEmbeddings(model="text-embedding-3-small")
    else:
        logger.v3("Using cached embeddings model")
    return _EMBEDDINGS_MODEL


def _get_tool_capability_embeddings() -> dict[str, np.ndarray]:
    """Get or compute embeddings for tool capabilities.
    
    Returns:
        Dictionary mapping tool names to their average capability embeddings
        
    Raises:
        RuntimeError: If error simulation is enabled
    """
    logger.v1("_get_tool_capability_embeddings() called")
    global _TOOL_CAPABILITY_EMBEDDINGS
    
    logger.v2(f"Checking if _TOOL_CAPABILITY_EMBEDDINGS is None: {_TOOL_CAPABILITY_EMBEDDINGS is None}")
    if _TOOL_CAPABILITY_EMBEDDINGS is None:
        logger.v2("Computing tool capability embeddings")
        embeddings_model = _get_embeddings_model()
        _TOOL_CAPABILITY_EMBEDDINGS = {}
        
        logger.v3(f"Processing {len(TOOL_CAPABILITIES)} tools")
        for tool_name, capability_examples in TOOL_CAPABILITIES.items():
            logger.v3(f"Processing tool '{tool_name}' with {len(capability_examples)} examples")
            # Compute embeddings for all examples
            example_embeddings = embeddings_model.embed_documents(capability_examples)
            # Average the embeddings to get a representative vector for this tool
            avg_embedding = np.mean(example_embeddings, axis=0)
            _TOOL_CAPABILITY_EMBEDDINGS[tool_name] = avg_embedding
            logger.v3(f"Computed average embedding for '{tool_name}' with shape {avg_embedding.shape}")
    else:
        logger.v3("Using cached tool capability embeddings")
    
    return _TOOL_CAPABILITY_EMBEDDINGS


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Compute cosine similarity between two vectors.
    
    Args:
        vec1: First vector
        vec2: Second vector
        
    Returns:
        Cosine similarity score between -1 and 1
    """
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot_product / (norm1 * norm2)


def should_call_tool(messages: list) -> bool:
    """Determine if the tool should be called using semantic similarity.
    
    Uses precomputed embeddings to compare the user's question against
    tool capability descriptions, rather than relying on keyword matching.
    
    Args:
        messages: List of messages
        
    Returns:
        True if tool should be called, False otherwise
    """
    logger.v1("should_call_tool() called")
    global _SIMULATE_ERROR
    
    logger.v2(f"Checking if messages list is empty: {not messages}")
    if not messages:
        logger.v2("Messages list is empty, returning False")
        return False
    
    last_message = messages[-1]
    logger.v2(f"Last message type: {type(last_message).__name__}")
    if not isinstance(last_message, HumanMessage):
        logger.v2("Last message is not HumanMessage, returning False")
        return False
    
    user_question = last_message.content
    logger.v3(f"User question: {user_question}")
    
    # Get embeddings for tool capabilities
    tool_embeddings = _get_tool_capability_embeddings()
    embeddings_model = _get_embeddings_model()
    
    logger.v3("Embedding user question")
    question_embedding = np.array(embeddings_model.embed_query(user_question))
    logger.v3(f"Question embedding shape: {question_embedding.shape}")
    
    # Compute similarity with each tool capability
    logger.v2(f"Computing similarity with {len(tool_embeddings)} tool capabilities")
    similarities = {}
    for tool_name, capability_embedding in tool_embeddings.items():
        sim = cosine_similarity(question_embedding, capability_embedding)
        similarities[tool_name] = sim
        logger.v3(f"Similarity with '{tool_name}': {sim:.4f}")
    
    # Check if any tool has higher similarity than "no_tool"
    # and exceeds a threshold (0.3 is a reasonable threshold)
    no_tool_similarity = similarities.get("no_tool", 0.0)
    logger.v2(f"no_tool similarity: {no_tool_similarity:.4f}")
    tool_similarities = {
        k: v for k, v in similarities.items() 
        if k != "no_tool" and v > no_tool_similarity
    }
    logger.v2(f"Tool similarities above no_tool: {len(tool_similarities)}")
    
    if tool_similarities:
        max_similarity = max(tool_similarities.values())
        # Use a lower threshold for mock embeddings (they may have different similarity characteristics)
        threshold = 0.15 if _USE_MOCK_EMBEDDINGS else 0.3
        logger.v2(f"Max similarity: {max_similarity:.4f}, threshold: {threshold}")
        # Only call tool if similarity is above threshold
        result = max_similarity > threshold
        logger.v2(f"Should call tool: {result}")
        return result
    
    logger.v2("No tool similarities found, returning False")
    return False


def select_tool_by_similarity(user_question: str) -> str:
    """Select which tool to use based on semantic similarity.
    
    Args:
        user_question: The user's question
        
    Returns:
        Tool name ("get_time" or "lookup_fact")
    """
    logger.v1("select_tool_by_similarity() called")
    
    logger.v3(f"User question: {user_question}")
    tool_embeddings = _get_tool_capability_embeddings()
    embeddings_model = _get_embeddings_model()
    
    logger.v3("Embedding user question for tool selection")
    question_embedding = np.array(embeddings_model.embed_query(user_question))
    
    # Compute similarity with each tool (excluding "no_tool")
    logger.v2("Computing similarity with get_time and lookup_fact tools")
    similarities = {}
    for tool_name in ["get_time", "lookup_fact"]:
        if tool_name in tool_embeddings:
            sim = cosine_similarity(question_embedding, tool_embeddings[tool_name])
            similarities[tool_name] = sim
            logger.v3(f"Similarity with '{tool_name}': {sim:.4f}")
    
    # Return the tool with highest similarity
    logger.v2(f"Found {len(similarities)} tool similarities")
    if similarities:
        selected = max(similarities.items(), key=lambda x: x[1])[0]
        logger.v2(f"Selected tool: {selected}")
        return selected
    
    # Default to lookup_fact if no clear match
    logger.v2("No similarities found, defaulting to lookup_fact")
    return "lookup_fact"


def llm_node(state: AgentState) -> AgentState:
    """LLM node that decides whether to call a tool.
    
    This node examines the user's message and determines if a tool call is needed.
    If yes, it returns a tool call message. If no, it routes directly to answer.
    
    Args:
        state: Current agent state
        
    Returns:
        Updated state with tool call decision
    """
    logger.v1("llm_node() called")
    messages = state["messages"]
    logger.v3(f"State messages count: {len(messages)}")
    
    logger.v2("Checking if tool should be called")
    if should_call_tool(messages):
        logger.v2("Tool should be called, selecting tool")
        # Get the user's question for semantic tool selection
        user_question = messages[-1].content if messages else ""
        logger.v3(f"User question: {user_question}")
        
        # Use semantic similarity to select the appropriate tool
        selected_tool = select_tool_by_similarity(user_question)
        logger.v3(f"Selected tool: {selected_tool}")
        
        # Create a tool call message
        logger.v2("Creating tool call message")
        tool_message = AIMessage(
            content="",
            tool_calls=[{
                "name": selected_tool,
                "args": {},
                "id": "tool_call_1"
            }]
        )
        logger.v2("Returning state with tool call message")
        return {
            "messages": [tool_message],
            "tool_result": None
        }
    else:
        logger.v2("No tool needed, routing directly to answer")
        # No tool needed, route to answer
        return {
            "messages": [],
            "tool_result": None
        }


def tool_node(state: AgentState) -> AgentState:
    """Tool node that executes a simple deterministic tool.
    
    This node processes tool calls and returns results.
    Supports two tools:
    - get_time: Returns current time as a string
    - lookup_fact: Looks up a fact from a hard-coded database
    
    Args:
        state: Current agent state
        
    Returns:
        Updated state with tool result
    """
    logger.v1("tool_node() called")
    messages = state["messages"]
    logger.v3(f"State messages count: {len(messages)}")
    
    # Find the last tool call
    logger.v2("Searching for tool call in messages")
    tool_call = None
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.tool_calls:
            tool_call = msg.tool_calls[0]
            logger.v3(f"Found tool call: {tool_call['name']}")
            break
    
    logger.v2(f"Tool call found: {tool_call is not None}")
    if not tool_call:
        logger.v2("No tool call found, returning error")
        return {
            "messages": [],
            "tool_result": "Error: No tool call found"
        }
    
    # Error simulation: Simulate corrupted state data where tool_call is a list instead of dict
    # This mimics how LangSmith would catch bad data - the error occurs naturally when the node
    # tries to access dict keys on a list. LangSmith traces this as a node execution error.
    global _SIMULATE_ERROR
    if _SIMULATE_ERROR:
        logger.v2("Error simulation enabled - corrupting tool_call data")
        # Replace tool_call dict with a list to simulate corrupted state
        # This will cause TypeError when trying to access tool_call["name"]
        tool_call = ["get_time", "lookup_fact"]  # List instead of dict
    
    # This will raise TypeError if tool_call is a list (corrupted state)
    # LangSmith will capture this error as occurring during tool_node execution
    tool_name = tool_call["name"]  # TypeError: list indices must be integers or slices, not str
    logger.v2(f"Executing tool: {tool_name}")
    
    if tool_name == "get_time":
        logger.v2("Executing get_time tool")
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        result = f"Current time: {current_time}"
        logger.v3(f"Time result: {result}")
    elif tool_name == "lookup_fact":
        logger.v2("Executing lookup_fact tool")
        # Extract keyword from the original user message
        user_message = None
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                user_message = msg.content.lower()
                logger.v3(f"Found user message: {user_message}")
                break
        
        # Try to find a matching fact
        logger.v2("Searching for matching fact")
        result = "No fact found."
        if user_message:
            logger.v3(f"Searching FACTS_DB with keys: {list(FACTS_DB.keys())}")
            for key, value in FACTS_DB.items():
                if key in user_message:
                    result = value
                    logger.v3(f"Found matching fact for '{key}': {result}")
                    break
            if result == "No fact found.":
                logger.v3("No matching fact found in database")
    else:
        logger.v2(f"Unknown tool: {tool_name}")
        result = f"Unknown tool: {tool_name}"
    
    # Create tool message
    logger.v2("Creating tool message with result")
    tool_message = ToolMessage(
        content=result,
        tool_call_id=tool_call["id"]
    )
    logger.v3(f"Tool result: {result}")
    
    return {
        "messages": [tool_message],
        "tool_result": result
    }


def answer_node(state: AgentState) -> AgentState:
    """Answer node that generates the final response.
    
    This node combines the conversation history and tool results
    to produce a final answer for the user.
    
    Args:
        state: Current agent state
        
    Returns:
        Updated state with final answer
    """
    logger.v1("answer_node() called")
    messages = state["messages"]
    tool_result = state.get("tool_result")
    logger.v3(f"State messages count: {len(messages)}, tool_result: {tool_result}")
    
    # Get the most recent user question
    logger.v2("Searching for user question in messages")
    user_question = None
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            user_question = msg.content
            logger.v3(f"Found user question: {user_question}")
            break
    
    # Build the final answer
    logger.v2(f"Building final answer, tool_result present: {tool_result is not None}")
    if tool_result:
        logger.v2("Using tool_result to build answer")
        # tool_result is always a string in the working version
        answer = f"Based on the information: {tool_result}"
        logger.v3(f"Answer from tool_result: {answer}")
    else:
        # Check if we're in mock mode
        global _USE_MOCK_EMBEDDINGS
        if _USE_MOCK_EMBEDDINGS:
            logger.v2("No tool_result and mock mode enabled, returning lorem ipsum")
            # Return lorem ipsum text when in mock mode to avoid LLM API calls
            answer = (
                "Lorem ipsum dolor sit amet, consectetur adipiscing elit. "
                "Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. "
                "Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris. "
                "\n\n"
                "[Note: This is mock text because mock mode is enabled and no tool was called. "
                "In production, this would use an LLM to generate a response.]"
            )
            logger.v3("Returning lorem ipsum answer")
        else:
            logger.v2("No tool_result, using LLM to generate answer")
            # Use LLM to generate answer if no tool was used
            logger.v3("Initializing ChatOpenAI model")
            llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
            logger.v3("Invoking LLM with messages")
            response = llm.invoke(messages)
            answer = response.content
            logger.v3(f"LLM generated answer: {answer}")
    
    # Add the final answer as an AI message
    logger.v2("Creating final AIMessage")
    final_message = AIMessage(content=answer)
    logger.v3(f"Final message content: {answer}")
    
    return {
        "messages": [final_message],
        "tool_result": tool_result
    }


def route_after_llm(state: AgentState) -> Literal["tool_node", "answer_node"]:
    """Routing function to determine next node after llm_node.
    
    Args:
        state: Current agent state
        
    Returns:
        Next node name: "tool_node" if tool call exists, "answer_node" otherwise
    """
    logger.v1("route_after_llm() called")
    messages = state["messages"]
    logger.v3(f"State messages count: {len(messages)}")
    
    # Check if there's a tool call in the messages
    logger.v2("Checking for tool calls in messages")
    for msg in messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            logger.v2("Found tool call, routing to tool_node")
            logger.v3(f"Tool call: {msg.tool_calls[0]['name']}")
            return "tool_node"
    
    logger.v2("No tool call found, routing to answer_node")
    return "answer_node"

