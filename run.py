#!/usr/bin/env python3
"""
Hive Interactive Agent Builder - Build and run agents on the fly.

Usage:
    python run.py                  # Interactive mode - build & run agents
    python run.py --help           # Show help
"""

import asyncio
import json
import sys
import os
from pathlib import Path
from dataclasses import dataclass

# Setup paths
ROOT_DIR = Path(__file__).parent
sys.path.insert(0, str(ROOT_DIR / 'core'))
sys.path.insert(0, str(ROOT_DIR / 'exports'))

# Load API keys from .env file
from dotenv import load_dotenv
load_dotenv(ROOT_DIR / '.env')

# API keys are loaded from .env file (CEREBRAS_API_KEY, GEMINI_API_KEY)

# Available LLM providers
LLM_PROVIDERS = {
    "cerebras": {
        "model": "cerebras/llama-3.3-70b",
        "name": "Cerebras (Llama 3.3 70B)",
    },
    "gemini": {
        "model": "gemini/gemini-2.0-flash",
        "name": "Google Gemini 2.0 Flash",
    },
}

# Default provider
CURRENT_PROVIDER = "gemini"


def print_banner():
    print("\n" + "=" * 60)
    print("  HIVE INTERACTIVE AGENT BUILDER")
    print("  Build custom AI agents on the fly")
    print("=" * 60 + "\n")


def print_step(step: str, msg: str):
    print(f"[{step}] {msg}")


@dataclass
class AgentBlueprint:
    """Blueprint for a dynamically created agent."""
    name: str
    description: str
    goal: str
    nodes: list
    input_key: str = "input"


# Pre-built agent templates
AGENT_TEMPLATES = {
    "research": {
        "name": "Research Agent",
        "description": "Research and explain any topic in depth",
        "goal": "Provide comprehensive information on a topic",
        "input_key": "topic",
        "nodes": [
            {
                "id": "analyze",
                "name": "Analyze Topic",
                "prompt": "Analyze the research topic. Identify key aspects, subtopics, and important questions to address.",
                "type": "llm_generate",
            },
            {
                "id": "research",
                "name": "Deep Research",
                "prompt": "Provide detailed information on each aspect identified. Include facts, explanations, and context.",
                "type": "llm_generate",
            },
            {
                "id": "synthesize",
                "name": "Synthesize Report",
                "prompt": "Create a comprehensive, well-organized report with sections, key findings, and a summary.",
                "type": "llm_generate",
            },
        ],
    },
    "code": {
        "name": "Code Assistant Agent",
        "description": "Help with coding tasks",
        "goal": "Analyze code problems and provide solutions",
        "input_key": "task",
        "nodes": [
            {
                "id": "understand",
                "name": "Understand Task",
                "prompt": "Analyze the coding task and break it down into steps.",
                "type": "llm_generate",
            },
            {
                "id": "solve",
                "name": "Write Solution",
                "prompt": "Write clean, well-commented code to solve the task.",
                "type": "llm_generate",
            },
            {
                "id": "explain",
                "name": "Explain Solution",
                "prompt": "Explain the solution and any important considerations.",
                "type": "llm_generate",
            },
        ],
    },
    "writer": {
        "name": "Content Writer Agent",
        "description": "Write articles, blogs, or other content",
        "goal": "Create well-written, engaging content",
        "input_key": "topic",
        "nodes": [
            {
                "id": "outline",
                "name": "Create Outline",
                "prompt": "Create a structured outline for the content.",
                "type": "llm_generate",
            },
            {
                "id": "draft",
                "name": "Write Draft",
                "prompt": "Write the full content based on the outline.",
                "type": "llm_generate",
            },
            {
                "id": "polish",
                "name": "Polish & Edit",
                "prompt": "Improve clarity, fix errors, and enhance engagement.",
                "type": "llm_generate",
            },
        ],
    },
    "analyst": {
        "name": "Data Analyst Agent",
        "description": "Analyze data and provide insights",
        "goal": "Extract meaningful insights from data",
        "input_key": "data",
        "nodes": [
            {
                "id": "examine",
                "name": "Examine Data",
                "prompt": "Examine the data structure and identify key patterns.",
                "type": "llm_generate",
            },
            {
                "id": "analyze",
                "name": "Analyze Trends",
                "prompt": "Perform detailed analysis and identify trends.",
                "type": "llm_generate",
            },
            {
                "id": "report",
                "name": "Generate Report",
                "prompt": "Create a clear report with findings and recommendations.",
                "type": "llm_generate",
            },
        ],
    },
}


async def run_dynamic_agent(blueprint: AgentBlueprint, user_input: str, provider: str = "gemini"):
    """Run a dynamically created agent."""
    from framework.graph import NodeSpec, EdgeSpec, EdgeCondition, Goal, SuccessCriterion
    from framework.graph.edge import GraphSpec
    from framework.runtime.agent_runtime import create_agent_runtime
    from framework.runtime.execution_stream import EntryPointSpec
    from framework.llm import LiteLLMProvider

    model = LLM_PROVIDERS[provider]["model"]
    print_step("INIT", f"Building {blueprint.name} with {LLM_PROVIDERS[provider]['name']}...")

    # Create goal
    goal = Goal(
        id=blueprint.name.lower().replace(" ", "-"),
        name=blueprint.name,
        description=blueprint.goal,
        success_criteria=[
            SuccessCriterion(
                id="completion",
                description="Successfully complete the task",
                metric="completed",
                target="true",
                weight=1.0,
            )
        ],
    )

    # Create nodes - all use llm_generate for simplicity (no external tools needed)
    nodes = []
    for i, node_def in enumerate(blueprint.nodes):
        node = NodeSpec(
            id=node_def["id"],
            name=node_def["name"],
            description=node_def.get("prompt", ""),
            node_type="llm_generate",  # Always use llm_generate (no external tools)
            input_keys=[blueprint.input_key] if i == 0 else ["previous_output"],
            output_keys=["output"] if i < len(blueprint.nodes) - 1 else ["result"],
            system_prompt=f"""You are an AI assistant performing this task: {node_def['name']}

Instructions: {node_def.get('prompt', '')}

Context from user: The user wants to {blueprint.goal}

IMPORTANT: Return your response as plain text. Be thorough and helpful.""",
            tools=[],  # No external tools - pure LLM
            max_retries=2,
        )
        nodes.append(node)

    # Create edges (linear flow)
    edges = []
    for i in range(len(nodes) - 1):
        edge = EdgeSpec(
            id=f"edge-{i}",
            source=nodes[i].id,
            target=nodes[i + 1].id,
            condition=EdgeCondition.ON_SUCCESS,
            priority=1,
        )
        edges.append(edge)

    # Create graph
    graph = GraphSpec(
        id=f"{blueprint.name.lower().replace(' ', '-')}-graph",
        goal_id=goal.id,
        version="1.0.0",
        entry_node=nodes[0].id,
        entry_points={"start": nodes[0].id},
        terminal_nodes=[nodes[-1].id],
        pause_nodes=[],
        nodes=nodes,
        edges=edges,
        default_model=model,
        max_tokens=4096,
    )

    # Create LLM provider
    llm = LiteLLMProvider(
        model=model,
    )

    # Create runtime
    storage_path = Path.home() / ".hive" / "dynamic_agents"
    storage_path.mkdir(parents=True, exist_ok=True)

    entry_points = [
        EntryPointSpec(
            id="start",
            name="Start",
            entry_node=nodes[0].id,
            trigger_type="manual",
            isolation_level="shared",
        )
    ]

    runtime = create_agent_runtime(
        graph=graph,
        goal=goal,
        storage_path=storage_path,
        entry_points=entry_points,
        llm=llm,
        tools=[],  # No external tools - pure LLM agents
        tool_executor=None,
    )

    print_step("RUN", "Executing agent...")
    print()

    # Run the agent
    await runtime.start()
    try:
        input_data = {blueprint.input_key: user_input}
        result = await runtime.trigger_and_wait("start", input_data, timeout=120.0)

        if result:
            print("\n" + "=" * 60)
            if result.success:
                print("SUCCESS")
                print("=" * 60)
                if result.output:
                    for key, value in result.output.items():
                        if isinstance(value, str):
                            print(f"\n{value}")
                        else:
                            print(f"\n{key}: {json.dumps(value, indent=2)}")
            else:
                print(f"FAILED: {result.error}")
            print("=" * 60)
            return result
        else:
            print("Timeout - no result received")
            return None

    finally:
        await runtime.stop()


async def create_custom_agent(description: str, provider: str = "gemini") -> AgentBlueprint:
    """Use LLM to create a custom agent from description."""
    from framework.llm import LiteLLMProvider

    model = LLM_PROVIDERS[provider]["model"]
    print_step("DESIGN", f"Designing custom agent with {LLM_PROVIDERS[provider]['name']}...")

    llm = LiteLLMProvider(model=model)

    prompt = f"""Design an AI agent based on this description: "{description}"

Return a JSON object with this exact structure:
{{
  "name": "Agent Name",
  "description": "What the agent does",
  "goal": "The agent's primary goal",
  "input_key": "the main input field name (e.g., topic, task, query)",
  "nodes": [
    {{
      "id": "step1",
      "name": "First Step Name",
      "prompt": "Instructions for this step"
    }},
    {{
      "id": "step2",
      "name": "Second Step Name",
      "prompt": "Instructions for this step"
    }}
  ]
}}

Create 2-4 nodes that work together as a pipeline. Each node does one thing well.
Return ONLY valid JSON, no markdown, no explanation."""

    response = llm.complete(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=2000,
    )

    try:
        # Parse the response
        content = response.content.strip()
        # Remove markdown code blocks if present
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        content = content.strip()

        agent_def = json.loads(content)

        return AgentBlueprint(
            name=agent_def["name"],
            description=agent_def["description"],
            goal=agent_def["goal"],
            input_key=agent_def.get("input_key", "input"),
            nodes=agent_def["nodes"],
        )
    except (json.JSONDecodeError, KeyError) as e:
        print(f"Failed to parse agent design: {e}")
        print("Using default research agent instead.")
        template = AGENT_TEMPLATES["research"]
        return AgentBlueprint(
            name=template["name"],
            description=template["description"],
            goal=template["goal"],
            input_key=template["input_key"],
            nodes=template["nodes"],
        )


def show_templates():
    """Show available agent templates."""
    print("\nAvailable agent types:\n")
    for key, template in AGENT_TEMPLATES.items():
        print(f"  {key:12} - {template['description']}")
    print(f"  {'custom':12} - Describe your own agent")
    print()


def show_providers():
    """Show available LLM providers."""
    print("Available LLM providers:\n")
    for key, provider in LLM_PROVIDERS.items():
        print(f"  {key:12} - {provider['name']}")
    print()


async def interactive_mode():
    """Run in interactive mode."""
    print_banner()

    # Choose LLM provider
    show_providers()
    provider_choice = input(f"Choose LLM provider (default: {CURRENT_PROVIDER}): ").strip().lower()
    if provider_choice not in LLM_PROVIDERS:
        provider_choice = CURRENT_PROVIDER
    print(f"\nUsing: {LLM_PROVIDERS[provider_choice]['name']}\n")

    while True:
        try:
            # Step 1: Ask what kind of agent
            print("What kind of agent do you want to build?\n")
            show_templates()

            agent_type = input("Enter agent type (or 'quit' to exit): ").strip().lower()

            if agent_type in ('quit', 'exit', 'q'):
                print("\nGoodbye!")
                break

            # Step 2: Get or create blueprint
            if agent_type == 'custom':
                print("\nDescribe the agent you want to build:")
                description = input("> ").strip()
                if not description:
                    print("No description provided.")
                    continue
                blueprint = await create_custom_agent(description, provider_choice)
            elif agent_type in AGENT_TEMPLATES:
                template = AGENT_TEMPLATES[agent_type]
                blueprint = AgentBlueprint(
                    name=template["name"],
                    description=template["description"],
                    goal=template["goal"],
                    input_key=template["input_key"],
                    nodes=template["nodes"],
                )
            else:
                print(f"Unknown type '{agent_type}'. Try again.\n")
                continue

            # Step 3: Show what we're building
            print(f"\nBuilding: {blueprint.name}")
            print(f"Goal: {blueprint.goal}")
            print(f"Nodes: {' -> '.join(n['id'] for n in blueprint.nodes)}")
            print()

            # Step 4: Get user input
            input_prompt = f"Enter your {blueprint.input_key}: "
            user_input = input(input_prompt).strip()

            if not user_input:
                print("No input provided.")
                continue

            # Step 5: Run the agent
            print()
            await run_dynamic_agent(blueprint, user_input, provider_choice)
            print()

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")
            import traceback
            traceback.print_exc()
            print()


def main():
    """Main entry point."""
    if len(sys.argv) > 1 and sys.argv[1] in ('--help', '-h', 'help'):
        print(__doc__)
        print("\nThis tool lets you interactively build and run AI agents.")
        print("\nAgent types:")
        for key, template in AGENT_TEMPLATES.items():
            print(f"  {key:12} - {template['description']}")
        print(f"  {'custom':12} - Describe your own agent")
        return

    asyncio.run(interactive_mode())


if __name__ == '__main__':
    main()
