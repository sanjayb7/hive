#!/usr/bin/env python3
"""
Hive Agent Builder - API Server
Simple API backend for the web UI.
"""

import asyncio
import json
import sys
import os
from pathlib import Path
from dataclasses import dataclass
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse
import threading

# Setup paths
ROOT_DIR = Path(__file__).parent
sys.path.insert(0, str(ROOT_DIR / 'core'))
sys.path.insert(0, str(ROOT_DIR / 'exports'))

# Load API keys from .env file
from dotenv import load_dotenv
load_dotenv(ROOT_DIR / '.env')

# API keys are loaded from .env file (CEREBRAS_API_KEY, GEMINI_API_KEY)

# LLM Providers
LLM_PROVIDERS = {
    "gemini": {
        "model": "gemini/gemini-2.0-flash",
        "name": "Google Gemini 2.0 Flash",
    },
    "cerebras": {
        "model": "cerebras/llama-3.3-70b",
        "name": "Cerebras (Llama 3.3 70B)",
    },
}

# Agent Templates
AGENT_TEMPLATES = {
    "research": {
        "name": "Research Agent",
        "description": "Research and explain any topic in depth",
        "goal": "Provide comprehensive information on a topic",
        "input_key": "topic",
        "nodes": [
            {"id": "analyze", "name": "Analyze Topic", "prompt": "Analyze the research topic. Identify key aspects, subtopics, and important questions to address."},
            {"id": "research", "name": "Deep Research", "prompt": "Provide detailed information on each aspect identified. Include facts, explanations, and context."},
            {"id": "synthesize", "name": "Synthesize Report", "prompt": "Create a comprehensive, well-organized report with sections, key findings, and a summary."},
        ],
    },
    "code": {
        "name": "Code Assistant",
        "description": "Help with coding tasks",
        "goal": "Analyze code problems and provide solutions",
        "input_key": "task",
        "nodes": [
            {"id": "understand", "name": "Understand Task", "prompt": "Analyze the coding task and break it down into steps."},
            {"id": "solve", "name": "Write Solution", "prompt": "Write clean, well-commented code to solve the task."},
            {"id": "explain", "name": "Explain Solution", "prompt": "Explain the solution and any important considerations."},
        ],
    },
    "writer": {
        "name": "Content Writer",
        "description": "Write articles, blogs, or other content",
        "goal": "Create well-written, engaging content",
        "input_key": "topic",
        "nodes": [
            {"id": "outline", "name": "Create Outline", "prompt": "Create a structured outline for the content."},
            {"id": "draft", "name": "Write Draft", "prompt": "Write the full content based on the outline."},
            {"id": "polish", "name": "Polish & Edit", "prompt": "Improve clarity, fix errors, and enhance engagement."},
        ],
    },
    "analyst": {
        "name": "Data Analyst",
        "description": "Analyze data and provide insights",
        "goal": "Extract meaningful insights from data",
        "input_key": "data",
        "nodes": [
            {"id": "examine", "name": "Examine Data", "prompt": "Examine the data structure and identify key patterns."},
            {"id": "analyze", "name": "Analyze Trends", "prompt": "Perform detailed analysis and identify trends."},
            {"id": "report", "name": "Generate Report", "prompt": "Create a clear report with findings and recommendations."},
        ],
    },
}


@dataclass
class AgentBlueprint:
    name: str
    description: str
    goal: str
    nodes: list
    input_key: str = "input"


async def run_agent_async(blueprint: AgentBlueprint, user_input: str, provider: str = "gemini"):
    """Run agent and return result."""
    from framework.graph import NodeSpec, EdgeSpec, EdgeCondition, Goal, SuccessCriterion
    from framework.graph.edge import GraphSpec
    from framework.runtime.agent_runtime import create_agent_runtime
    from framework.runtime.execution_stream import EntryPointSpec
    from framework.llm import LiteLLMProvider

    model = LLM_PROVIDERS[provider]["model"]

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

    nodes = []
    for i, node_def in enumerate(blueprint.nodes):
        node = NodeSpec(
            id=node_def["id"],
            name=node_def["name"],
            description=node_def.get("prompt", ""),
            node_type="llm_generate",
            input_keys=[blueprint.input_key] if i == 0 else ["previous_output"],
            output_keys=["output"] if i < len(blueprint.nodes) - 1 else ["result"],
            system_prompt=f"""You are an AI assistant performing this task: {node_def['name']}

Instructions: {node_def.get('prompt', '')}

Context from user: The user wants to {blueprint.goal}

IMPORTANT: Return your response as plain text. Be thorough and helpful.""",
            tools=[],
            max_retries=2,
        )
        nodes.append(node)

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

    llm = LiteLLMProvider(model=model)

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
        tools=[],
        tool_executor=None,
    )

    await runtime.start()
    try:
        input_data = {blueprint.input_key: user_input}
        result = await runtime.trigger_and_wait("start", input_data, timeout=120.0)

        if result:
            if result.success:
                output_text = ""
                if result.output:
                    for key, value in result.output.items():
                        if isinstance(value, str):
                            output_text += value
                        else:
                            output_text += json.dumps(value, indent=2)
                return {"success": True, "output": output_text}
            else:
                return {"success": False, "error": str(result.error)}
        else:
            return {"success": False, "error": "Timeout - no result received"}
    finally:
        await runtime.stop()


def run_agent_sync(blueprint, user_input, provider):
    """Synchronous wrapper for async agent runner."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(run_agent_async(blueprint, user_input, provider))
    finally:
        loop.close()


class APIHandler(BaseHTTPRequestHandler):
    def _send_cors_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')

    def _send_json(self, data, status=200):
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_OPTIONS(self):
        self.send_response(200)
        self._send_cors_headers()
        self.end_headers()

    def do_GET(self):
        path = urlparse(self.path).path

        if path == '/':
            # Serve the HTML file
            try:
                with open(ROOT_DIR / 'index.html', 'rb') as f:
                    content = f.read()
                self.send_response(200)
                self.send_header('Content-Type', 'text/html')
                self.end_headers()
                self.wfile.write(content)
            except FileNotFoundError:
                self._send_json({"error": "index.html not found"}, 404)
        elif path == '/api/providers':
            self._send_json(LLM_PROVIDERS)
        elif path == '/api/templates':
            self._send_json(AGENT_TEMPLATES)
        else:
            self._send_json({"error": "Not found"}, 404)

    def do_POST(self):
        path = urlparse(self.path).path

        if path == '/api/run':
            content_length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_length)

            try:
                data = json.loads(body)
                agent_type = data.get('agent_type')
                user_input = data.get('input')
                provider = data.get('provider', 'gemini')

                if not agent_type or not user_input:
                    self._send_json({"success": False, "error": "Missing agent_type or input"}, 400)
                    return

                if agent_type not in AGENT_TEMPLATES:
                    self._send_json({"success": False, "error": f"Unknown agent type: {agent_type}"}, 400)
                    return

                template = AGENT_TEMPLATES[agent_type]
                blueprint = AgentBlueprint(
                    name=template["name"],
                    description=template["description"],
                    goal=template["goal"],
                    input_key=template["input_key"],
                    nodes=template["nodes"],
                )

                print(f"Running {blueprint.name} with {provider}...")
                result = run_agent_sync(blueprint, user_input, provider)
                print(f"Done: {'success' if result.get('success') else 'error'}")
                self._send_json(result)

            except json.JSONDecodeError:
                self._send_json({"success": False, "error": "Invalid JSON"}, 400)
            except Exception as e:
                print(f"Error: {e}")
                self._send_json({"success": False, "error": str(e)}, 500)
        else:
            self._send_json({"error": "Not found"}, 404)

    def log_message(self, format, *args):
        print(f"[API] {args[0]}")


class ReusableHTTPServer(HTTPServer):
    allow_reuse_address = True


def main():
    port = 8080
    server = ReusableHTTPServer(('0.0.0.0', port), APIHandler)

    print("\n" + "=" * 50)
    print("  HIVE AGENT BUILDER - API Server")
    print("=" * 50)
    print(f"\n  Open in browser: http://localhost:{port}")
    print(f"  API endpoint:    http://localhost:{port}/api/run")
    print("\n  Press Ctrl+C to stop\n")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.shutdown()


if __name__ == '__main__':
    main()
