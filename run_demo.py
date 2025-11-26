#!/usr/bin/env python3
"""CLI entrypoint for running the LangGraph demo agent.

Usage:
    # Run with a question
    python run_demo.py "What time is it?"
    python run_demo.py "What is Sacramento?"
    python run_demo.py -e "What time is it?"  # Simulate error
    
    # Run with multiple words (all collapsed into question)
    python run_demo.py What time is it in Sacramento?
    
    # Run in interactive mode (no question provided)
    python run_demo.py
    python run_demo.py -m  # Interactive mode with mock enabled
"""

import argparse
import os
import sys
from demo_graph.graph import create_graph
from demo_graph.state import AgentState
from demo_graph.nodes import set_mock_mode
from demo_graph.logging_config import setup_logging
from langchain_core.messages import HumanMessage, AIMessage


def main():
    """Main entrypoint for the demo."""
    parser = argparse.ArgumentParser(
        description="Run the LangGraph demo agent",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="The question to ask the agent (optional, will prompt if not provided)"
    )
    parser.add_argument(
        "-e", "--error",
        action="store_true",
        help="Simulate an error (useful for debugging demos)"
    )
    parser.add_argument(
        "-m", "--mock",
        action="store_true",
        help="Use mock mode (useful for demo purposes)"
    )
    parser.add_argument(
        "-v", "--verbose",
        action="count",
        default=0,
        help="Increase verbosity (-v for V1, -vv for V1+V2, -vvv for V1+V2+V3)"
    )
    
    # Parse known args first to handle remaining arguments
    args, remaining = parser.parse_known_args()
    
    # Collapse remaining arguments into the question if question was provided
    if args.question and remaining:
        args.question = args.question + " " + " ".join(remaining)
    elif remaining:
        # If no question but remaining args, use them as the question
        args.question = " ".join(remaining)
    
    # Setup logging based on verbosity
    setup_logging(verbosity=args.verbose)
    
    # Check LangSmith configuration
    tracing_enabled = os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true"
    langsmith_api_key = os.getenv("LANGCHAIN_API_KEY") or os.getenv("LANGSMITH_API_KEY")
    langsmith_project = os.getenv("LANGCHAIN_PROJECT") or os.getenv("LANGSMITH_PROJECT")
    
    if tracing_enabled and langsmith_api_key:
        print(f"✓ LangSmith tracing enabled", file=sys.stderr)
        if langsmith_project:
            print(f"  Project: {langsmith_project}", file=sys.stderr)
        print(f"  View traces at: https://smith.langchain.com", file=sys.stderr)
    else:
        print("⚠ LangSmith tracing not enabled", file=sys.stderr)
        if not tracing_enabled:
            print("  Set LANGCHAIN_TRACING_V2=true to enable", file=sys.stderr)
        if not langsmith_api_key:
            print("  Set LANGCHAIN_API_KEY to your LangSmith API key", file=sys.stderr)
        print("", file=sys.stderr)
    
    # Enable mock mode if requested, otherwise use real API calls
    # If -e flag is set, enable error simulation
    set_mock_mode(use_mock=args.mock, simulate_error=args.error)
    
    # Note: OPENAI_API_KEY is not required when using mock mode
    if not args.mock and not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY environment variable not set (use -m for mock mode)", file=sys.stderr)
        sys.exit(1)
    
    # Create the graph
    graph = create_graph()
    
    def run_question(user_question: str):
        """Run a single question through the graph."""
        # Initialize state with user message
        initial_state: AgentState = {
            "messages": [HumanMessage(content=user_question)],
            "tool_result": None
        }
        
        # Run the graph
        print(f"Question: {user_question}\n", file=sys.stderr)
        if args.error:
            print("Running graph with error simulation...", file=sys.stderr)
        else:
            print("Running graph...", file=sys.stderr)
        
        try:
            final_state = graph.invoke(initial_state)
            
            # Extract and print the final answer (last AI message)
            messages = final_state["messages"]
            # Find the last AIMessage (the final answer)
            for msg in reversed(messages):
                if isinstance(msg, AIMessage) and msg.content:
                    print(msg.content)
                    break
            else:
                # Fallback: print any message with content if no AIMessage found
                print("No answer generated", file=sys.stderr)
                for msg in messages:
                    if hasattr(msg, "content") and msg.content:
                        print(f"Debug - found message: {type(msg).__name__}: {msg.content}", file=sys.stderr)
            
            # Show LangSmith trace info if enabled
            if tracing_enabled and langsmith_api_key:
                print("", file=sys.stderr)
                print("✓ Execution completed. Check LangSmith for the trace:", file=sys.stderr)
                if langsmith_project:
                    print(f"  https://smith.langchain.com/o/{os.getenv('LANGCHAIN_ENDPOINT', 'default')}/projects/p/{langsmith_project}", file=sys.stderr)
                else:
                    print(f"  https://smith.langchain.com", file=sys.stderr)
        except Exception as e:
            if args.error:
                print(f"\n✗ Error occurred (as expected with -e flag): {e}", file=sys.stderr)
                print("\nThis demonstrates how errors appear in LangSmith!", file=sys.stderr)
                if tracing_enabled and langsmith_api_key:
                    print("\nCheck LangSmith to see the error trace:", file=sys.stderr)
                    if langsmith_project:
                        print(f"  https://smith.langchain.com/o/{os.getenv('LANGCHAIN_ENDPOINT', 'default')}/projects/p/{langsmith_project}", file=sys.stderr)
                    else:
                        print(f"  https://smith.langchain.com", file=sys.stderr)
            raise
    
    # If question provided, run it once
    if args.question:
        run_question(args.question)
    else:
        # Enter interactive loop
        print("Entering interactive mode. Type your questions (or 'quit'/'exit' to stop):\n", file=sys.stderr)
        try:
            while True:
                try:
                    user_question = input("> ").strip()
                    if not user_question:
                        continue
                    if user_question.lower() in ("quit", "exit", "q"):
                        print("Goodbye!", file=sys.stderr)
                        break
                    print("", file=sys.stderr)  # Add blank line
                    run_question(user_question)
                    print("", file=sys.stderr)  # Add blank line between questions
                except KeyboardInterrupt:
                    print("\n\nGoodbye!", file=sys.stderr)
                    break
                except EOFError:
                    print("\nGoodbye!", file=sys.stderr)
                    break
        except KeyboardInterrupt:
            print("\nGoodbye!", file=sys.stderr)


if __name__ == "__main__":
    main()

