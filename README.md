# LangGraph Demo Application

A minimal but production-quality demo application showcasing LangGraph agent orchestration with LangSmith tracing.

## Overview

This demo implements a simple LangGraph-based agent with:

- **State management**: AgentState with messages and tool results
- **Three nodes**: `llm_node`, `tool_node`, and `answer_node`
- **Simple tools**: Get current time or lookup hard-coded facts
- **LangSmith integration**: Full tracing for debugging and observability
- **Broken variant**: Intentional bug for demonstrating LangSmith debugging capabilities

## Project Structure

```bash
.
├── demo_graph/
│   ├── __init__.py
│   ├── state.py          # AgentState definition
│   ├── nodes.py          # Node implementations (llm, tool, answer)
│   └── graph.py          # Graph construction and routing
├── run_demo.py           # CLI entrypoint
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Environment Variables

Create a `.env` file or export the following:

```bash
# Optional: Only needed if you want to use real API calls (demo uses mocks by default)
export OPENAI_API_KEY="your-openai-api-key"

# Optional but recommended for LangSmith tracing
export LANGCHAIN_TRACING_V2="true"
export LANGCHAIN_API_KEY="your-langsmith-api-key"
export LANGCHAIN_PROJECT="langgraph-demo"  # Optional: project name (not UUID) - will be created if it doesn't exist
```

**Note**: The demo uses mock embeddings by default (with `-m` flag), so `OPENAI_API_KEY` is not required. When mock mode is enabled, `answer_node` returns lorem ipsum text instead of calling the LLM, avoiding API calls entirely. Without `-m`, the demo will use real API calls and require `OPENAI_API_KEY`.

**Note**: If you’re already using LangSmith elsewhere, this demo will use your existing project unless you override `LANGCHAIN_PROJECT`.

### 3. Verify Setup

```bash
python -c "from demo_graph.graph import create_graph; print('Setup successful!')"
```

## Usage

### Running the Demo

```bash
# Normal execution
python run_demo.py [-m] [-e] [-v|-vv|-vvv] "your question here"

# Mock mode on, normal run
python run_demo.py -m "What time is it?"

# Mock + error simulation
python run_demo.py -m -e "What time is it?"

# No mock, real API call
python run_demo.py "Tell me about Python"
```

**Note**: Use the `-m` flag to enable mock mode (avoids API quota issues). Embeddings are generated deterministically without making API calls.

**Error Simulation**: Use the `-e` flag to simulate an error for debugging demonstrations:

```bash
python run_demo.py -m -e "What time is it?"
```

This will:

- Corrupt state data in `tool_node` (simulating bad data passed between nodes)
- Cause a `TypeError` when the node tries to access corrupted data
- Show how LangSmith captures and displays node execution errors

The agent will:

1. Process your question in `llm_node` using semantic similarity (not keywords)
2. Route to `tool_node` if a tool is needed based on semantic matching
3. Generate a final answer in `answer_node`
4. Print the result to stdout

**Verbose Logging**: Use `-v`, `-vv`, or `-vvv` for increasing levels of debug output:

```bash
python run_demo.py -m -vv "What time is it?"
```

## How It Works

### State

The `AgentState` contains:

- `messages`: List of LangChain messages (user, assistant, tool)
- `tool_result`: Optional result from tool execution

### Nodes

1. **llm_node**: Analyzes the user message and decides whether to call a tool
   - Routes to `tool_node` if keywords like "time" or "lookup" are detected
   - Routes to `answer_node` otherwise

2. **tool_node**: Executes simple deterministic tools
   - `get_time`: Returns current time as a string
   - `lookup_fact`: Looks up facts from a hard-coded database

3. **answer_node**: Generates the final response
   - Combines conversation history and tool results
   - Uses LLM if no tool was called

### Graph Flow

```bash
START → llm_node → [conditional routing]
                      ├─→ tool_node → answer_node → END
                      └─→ answer_node → END
```

## LangSmith Integration

When `LANGCHAIN_TRACING_V2=true` and `LANGCHAIN_API_KEY` are set, all graph executions are automatically traced in LangSmith.

**Note**: Use `LANGCHAIN_PROJECT` (or `LANGSMITH_PROJECT`) to specify the project name (not UUID). If the project doesn't exist, it will be created automatically when the first trace is logged.

### Setting Up LangSmith

1. **Get your LangSmith API key**:
   - Sign up at [LangSmith](https://smith.langchain.com)
   - Go to Settings → API Keys
   - Create a new API key

2. **Set environment variables**:

   ```bash
   export LANGCHAIN_TRACING_V2="true"
   export LANGCHAIN_API_KEY="your-langsmith-api-key-here"
   export LANGCHAIN_PROJECT="langgraph-demo"  # Optional: project name
   ```

3. **Run the demo**:

   ```bash
   python run_demo.py -m "What time is it?"
   ```

4. **View traces**:
   - The script will show a message if tracing is enabled
   - Visit [LangSmith Dashboard](https://smith.langchain.com)
   - Navigate to the "Traces" or "Projects" section
   - Look for your project (default: "default" or the name you set in `LANGCHAIN_PROJECT`)
   - Click on a trace to see the node-by-node execution

### What You'll See in LangSmith

- **Execution traces**: Each graph run appears as a trace
- **Node-by-node flow**: See each node (`llm_node`, `tool_node`, `answer_node`) as separate steps
- **State transitions**: View the state at each node
- **Errors**: When using `-e` flag, see the error in `tool_node` with full stack trace
- **Timing**: See how long each node took to execute
- **Inputs/Outputs**: See what data was passed between nodes

### Troubleshooting

If you don't see traces in LangSmith:

1. **Check environment variables**:

   ```bash
   echo $LANGCHAIN_TRACING_V2  # Should be "true"
   echo $LANGCHAIN_API_KEY     # Should show your API key
   ```

2. **Verify the API key is valid**: The script will show a warning if tracing isn't enabled

3. **Check the project name**: Make sure you're looking at the right project in LangSmith

4. **Wait a few seconds**: Traces may take a moment to appear in the UI

5. **Check for errors**: If there are connection errors, they'll appear in the console

## Debugging with Error Simulation

Use the `-e` flag to simulate errors and see how LangSmith captures them:

1. **Run with error simulation**:

   ```bash
   python run_demo.py -m -e "What time is it?"
   ```

2. **Check LangSmith for the failed trace**:
   - The error occurs in `tool_node` when it tries to access corrupted state data
   - LangSmith shows the full stack trace and node execution flow

3. **Inspect the error**:
   - See which node failed (`tool_node`)
   - View the state at the time of error
   - Understand how corrupted data (list instead of dict) caused the TypeError

4. **Debug the issue**:
   - Trace the execution path: `llm_node` → `tool_node` (error here)
   - See what data was passed between nodes
   - Identify the type mismatch that caused the failure

## Development

### Adding New Tools

Edit `demo_graph/nodes.py`:

1. Add tool logic in `tool_node`
2. Update `should_call_tool` to detect new keywords
3. Update `llm_node` to create appropriate tool calls

### Modifying State

Edit `demo_graph/state.py` to add new state fields. Remember to update all nodes that use the state.

### Changing Graph Structure

Edit `demo_graph/graph.py` to modify the graph topology, add nodes, or change routing logic.

## License

This is a demo application for educational purposes.
