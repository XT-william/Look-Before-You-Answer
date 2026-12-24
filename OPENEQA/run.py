"""OpenEQA question -> SuperNav navigation -> visual review -> answer."""
import argparse
import asyncio
import base64
from datetime import datetime
from getpass import getpass
from itertools import groupby, pairwise
from math import dist
import json
import os
from pathlib import Path
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult, TextContent
from openai import AsyncOpenAI

from runtime import HERE, local_environment
from supernav.runtime.cloud_agent import tool_output

DECISION_FORMAT = {
    "type": "json_schema", "name": "eqa_decision", "strict": True,
    "schema": {
        "type": "object", "additionalProperties": False,
        "properties": {
            "action": {"type": "string", "enum": ["navigate", "answer", "unanswerable"]},
            "navigation_goal": {"type": "string"},
            "observation_requirement": {"type": "string"},
            "answer": {"type": "string"},
            "evidence": {"type": "string"},
        },
        "required": ["action", "navigation_goal", "observation_requirement", "answer", "evidence"],
    },
}
PLANNER_PROMPT = """You are the question planner and visual answerer for OpenEQA.
Use the original question and actual simulator images. You never receive reference answers.
Answer using as few movement steps as possible. Inspect the latest front, right, back,
and left views and recall earlier observations. If even a partial or ambiguous visual
clue supports a particular answer, answer now in concise English and cite that clue.
Distinguish clues to the answer from clues about where to look: stairs suggest a route
upstairs, but tell you nothing about the color of a cushion upstairs.

If you still cannot answer and movement is available, use the question to compare the
four current views. Choose ONE visible object or landmark whose nearby viewpoint is most
likely to reveal the missing evidence. Prefer a short approach when two views are equally
promising. In navigation_goal, name its exact view (front/right/back/left), identify it by
a visible feature, and specify the small area to approach. In observation_requirement,
ask for the new surround from that area and end the subtask there. Keep both fields local;
leave pixel selection to SuperNav. You choose the next landmark after seeing the new views.
For example, if the right view shows a staircase and the question concerns an upstairs
room, give the goal "In the right view, approach the foot of the visible staircase" and
request "Return the surround from the foot of the stairs." Leave the upstairs search
for your next decision. Choose unanswerable only when navigation has ended and none of
the observed views contained a clue supporting an answer.
Leave fields irrelevant to the chosen action empty. Scene selection and
Habitat initialization are owned by the local program; do not invent scene paths or poses.
"""
FINISH_TOOL = {
    "type": "function", "name": "eqa_finish_navigation",
    "description": "Finish this navigation subtask and hand current observations to the EQA planner. Keeps Habitat and robot pose alive.",
    "parameters": {
        "type": "object", "properties": {
            "outcome": {"type": "string", "enum": ["achieved", "blocked"]},
            "summary": {"type": "string", "description": "Observed landmarks, current view and why this subtask ended."},
        }, "required": ["outcome", "summary"],
    },
}


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def prepare_question(question_id, config, start=None):
    questions = json.loads((HERE / "hm3d-questions-only.json").read_text())
    question = next(row for row in questions if row["question_id"] == question_id)
    scene_id = question["episode_history"].rsplit("-", 1)[1]
    scene = next(Path(config["scene_root"]).rglob(f"{scene_id}.basis.glb"))
    init = {"scene": str(scene.resolve()), "depth": True, "sensor_height": config["sensor_height"],
            "default_agent_navmesh": False}
    if "agent_height" in config:
        init["agent_height"] = config["agent_height"]
    if start is not None:
        init.update(start)
    return {"question": question, "init": init,
            "spawn_source": "explicit_start" if start is not None else "simulator_default_spawn"}


def save_observation(directory, name, response):
    save_json(directory / f"{name}.json", [item.text for item in response.content if item.type == "text"])
    images = [item for item in response.content if item.type == "image"]
    for direction, item in zip(("front", "right", "back", "left"), images):
        (directory / f"{name}-{direction}.png").write_bytes(base64.b64decode(item.data))


async def decide(client, config, question, observation, previous_response_id, navigation_report, budget):
    content = [{"type": "input_text", "text": json.dumps({
        "question": question["question"], "category": question["category"],
        "navigation_report": navigation_report, "movement_runs_remaining": budget["remaining"],
    }, ensure_ascii=False)}]
    content.extend(tool_output(observation))
    actions = ["navigate", "answer", "unanswerable"]
    if budget["exhausted"]:
        actions = ["answer", "unanswerable"]
        content.append({"type": "input_text", "text": "Movement budget exhausted. Give the most likely answer from even partial visual clues. Choose unanswerable only if no relevant clue was observed in any view."})
    schema = DECISION_FORMAT["schema"]
    properties = {**schema["properties"], "action": {"type": "string", "enum": actions}}
    decision_format = {**DECISION_FORMAT, "schema": {**schema, "properties": properties}}
    return await client.responses.create(
        model=config["model"], reasoning={"effort": config["reasoning_effort"]},
        instructions=PLANNER_PROMPT, input=[{"role": "user", "content": content}],
        previous_response_id=previous_response_id, text={"format": decision_format},
    )


async def navigate(client, mcp, config, decision, observation, history, directory, budget, reference=()):
    tools = [{"type": "function", "name": t.name, "description": t.description,
              "parameters": t.inputSchema} for t in (await mcp.list_tools()).tools
             if t.name not in {"hab_init_scene", "hab_close_session"}]
    for tool in tools:
        if tool["name"] == "hab_local_navigate":
            tool["parameters"]["properties"].pop("max_steps", None)
    prompt = (
        "Read the complete global-navigation-learned-executor and localnav-pointnav Skills, "
        "including their required references. You are executing ONE subtask of an ongoing EQA episode. "
        "The local program has already initialized Habitat; the attached images are its latest surround. "
        "Do not initialize or reset the scene. Use the original visual census, pixel selection, "
        f"navigation and recovery rules. The question can start {budget['remaining']} more runs. "
        "Consecutive identical movements count as one run, even across calls. "
        "The last run can continue. When the budget is exhausted, finish using the latest images. "
        "For this EQA integration ONLY, replace the Skills' hab_close_session lifecycle with "
        "eqa_finish_navigation(outcome, summary). This finishes the subtask WITHOUT closing Habitat. "
        "After its successful return, end your answer without further tool calls. "
        "Use the hosted filesystem only to read supplied Skills; perceive and move only through MCP.\n"
        f"Navigation goal: {decision['navigation_goal']}\n"
        f"Required observation: {decision['observation_requirement']}\n"
        f"Earlier subtask reports (not ground truth): {json.dumps(history, ensure_ascii=False)}"
    )
    request = {
        "agent_id": config["agent_id"],
        "agent": {"model": config["model"], "reasoning": {"effort": config["reasoning_effort"]},
                  "tools": tools + [FINISH_TOOL]},
        "environment": {"type": "openai_hosted", "skills": config["skills"]},
        "input": [{"role": "user", "content": [{"type": "input_text", "text": prompt}, *reference, *tool_output(observation)]}],
        "stream": True,
    }
    save_json(directory / "navigation-request.json", request)
    stream = (await client.beta.agents.sessions.create(**request)).with_result_collection()
    with (directory / "navigation-events.jsonl").open("w") as events, (directory / "tool-calls.jsonl").open("w") as calls:
        async with stream:
            async for event in stream:
                events.write(event.to_json(indent=None) + "\n")
                events.flush()
                if event.type == "agent.session.requires_action":
                    for call in event.session.required_actions:
                        args = dict(call.arguments)
                        if call.name in {"hab_local_navigate", "hab_turn"}:
                            args["include_images"] = True
                        calls.write(json.dumps({"name": call.name, "arguments": args, "remaining_before": budget["remaining"]}, ensure_ascii=False) + "\n")
                        calls.flush()
                        print(f"  {call.name}: {args} ({budget['remaining']} new runs left)", flush=True)
                        if call.name == "eqa_finish_navigation":
                            report = call.arguments
                            response = CallToolResult(content=[TextContent(type="text", text=json.dumps({
                                "subtask_finished": True, "habitat_session_closed": False, **report,
                            }))])
                        elif budget["exhausted"]:
                            response = CallToolResult(content=[TextContent(type="text", text="Movement budget exhausted. Finish the subtask.")])
                        else:
                            response = await mcp.call_tool(call.name, args)
                            if call.name in {"hab_local_navigate", "hab_turn"}:
                                movement = json.loads(response.content[0].text)
                                budget = movement["movement_budget"]
                                if budget["exhausted"]:
                                    report = {"outcome": "budget_exhausted", "summary": "Task movement budget exhausted."}
                            if any(item.type == "image" for item in response.content):
                                observation = response
                        await client.beta.agents.sessions.events.create(event.session.id, events=[{
                            "type": "agent.session.input.tool_result", "turn_id": call.turn_id,
                            "call_id": call.call_id, "success": not response.isError,
                            "output": tool_output(response),
                        }])
                if event.type == "agent.session.idle":
                    break
            result = await stream.get_final_result()
    save_json(directory / "navigation-result.json", {
        "session_id": result.session_id, "output_text": result.output_text, "report": report, "remaining_steps": budget["remaining"],
    })
    save_observation(directory, "last-observation", observation)
    return observation, report, budget


async def run_episode(client, mcp, config, task, directory, graph=None):
    save_json(directory / "task.json", task)
    save_json(directory / "config.json", config)
    observation = await mcp.call_tool("hab_init_scene", {**task["init"], "movement_runs": config["max_steps"]})
    save_observation(directory, "initial-observation", observation)
    if graph is not None:
        await graph.update(client, config, task["question"])
    previous_response_id = None
    history = []
    round_index = 0
    budget = {"remaining": config["max_steps"], "exhausted": config["max_steps"] == 0}
    while True:
        round_dir = directory / f"round-{round_index:03d}"
        round_dir.mkdir()
        if graph is not None:
            print(f"问答决策 {round_index + 1}，已用 {config['max_steps'] - budget['remaining']}/{config['max_steps']} 个合并步。", flush=True)
        response = await decide(client, config, task["question"], observation, previous_response_id, history, budget)
        save_json(round_dir / "planner-response.json", response.model_dump(mode="json"))
        decision = json.loads(response.output_text)
        reference = ()
        if graph is not None:
            decision, reference = await graph.query(decision, budget)
        save_json(round_dir / "decision.json", decision)
        previous_response_id = response.id
        if decision["action"] != "navigate":
            closed = await mcp.call_tool("hab_close_session", {
                "outcome": "achieved" if decision["action"] == "answer" else "blocked",
                "reason": decision["evidence"],
            })
            save_json(directory / "close-result.json", closed.model_dump(mode="json"))
            session_id = json.loads(closed.content[0].text)["session_id"]
            trace_root = directory if graph is not None else HERE / "artifacts"
            trace = trace_root / "primitive-traces" / f"{session_id}.primitive.jsonl"
            events = (json.loads(line) for line in trace.read_text().splitlines())
            route = []
            for action, steps in groupby(pairwise(events), key=lambda pair: pair[1]["action"]):
                if action not in {"move_forward", "move_backward", "turn_left", "turn_right"}:
                    continue
                steps = list(steps)
                segment = {"action": action, "primitive_steps": len(steps)}
                if action.startswith("turn_"):
                    segment["degrees"] = len(steps) * 10
                else:
                    segment["distance_m"] = round(sum(dist(a["position"][::2], b["position"][::2])
                                                      for a, b in steps), 3)
                route.append(segment)
            result = {"question_id": task["question"]["question_id"], "question": task["question"]["question"],
                      "status": decision["action"],
                      "answer": decision["answer"], "evidence": decision["evidence"],
                      "step_budget": config["max_steps"], "primitive_steps": sum(s["primitive_steps"] for s in route),
                      "steps_used": len(route), "route": route,
                      "navigation_rounds": round_index, "spawn_source": task["spawn_source"]}
            if graph is None:
                save_json(directory / "result.json", result)
            else:
                graph.finish(result)
            return result
        print(json.dumps(decision, ensure_ascii=False, indent=2), flush=True)
        before = budget["remaining"]
        observation, report, budget = await navigate(client, mcp, config, decision, observation, history, round_dir, budget, reference)
        if graph is not None:
            await graph.update(client, config, task["question"])
        history.append({"navigation_goal": decision["navigation_goal"], "steps_used": before - budget["remaining"], **report})
        round_index += 1


async def connect(config, task, directory, api_key, graph=None, env=None):
    server = StdioServerParameters(command=sys.executable, args=["-m", "supernav", "mcp", "--transport", "stdio"],
                                   env=local_environment(config) if env is None else env)
    with (directory / "mcp.log").open("w") as log:
        async with stdio_client(server, errlog=log) as (read, write):
            async with ClientSession(read, write) as mcp, AsyncOpenAI(api_key=api_key, max_retries=0) as client:
                await mcp.initialize()
                return await run_episode(client, mcp, config, task, directory, graph)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question-id", required=True)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--start", type=Path, help="JSON with start_position and start_rotation; otherwise simulator default spawn")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-steps", type=int, help="Total runs of consecutive identical movements for the entire question")
    parser.add_argument("--graph", action="store_true", help="Enable per-question semantic graph memory")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    if args.max_steps is not None:
        config["max_steps"] = args.max_steps
    start = json.loads(args.start.read_text()) if args.start is not None else None
    task = prepare_question(args.question_id, config, start)
    output_root = HERE.parent / "graph" if args.graph else HERE
    directory = args.output or output_root / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    directory.mkdir(parents=True)
    api_key = os.environ.get("OPENAI_API_KEY") or getpass("OPENAI_API_KEY: ").strip()
    print(f"Scene: {task['init']['scene']}\nOutputs: {directory}", flush=True)
    if args.graph:
        sys.path.insert(0, str(HERE.parent))
        from graph.run import connect_graph
        result = asyncio.run(connect_graph(connect, local_environment(config), config, task, directory.resolve(), api_key))
    else:
        result = asyncio.run(connect(config, task, directory, api_key))
    print(f"问题：{result['question']}")
    if result["status"] == "answer":
        print(f"答案：{result['answer']}")
    else:
        print(f"无法作答：{result['evidence']}")


if __name__ == "__main__":
    main()
