"""Optional graph memory for the existing OpenEQA episode loop."""
import json
from pathlib import Path
import secrets
import subprocess
import sys

from graph.export_map import export_map
from graph.memory import SemanticGraph
from graph.vision import Vision, surround, text


class GraphModule:
    def __init__(self, directory):
        self.directory = directory
        self.map = SemanticGraph()
        self.frames = []
        self.rounds = []
        self.route = []
        self.closer_view = None
        self.target = None

    async def update(self, client, config, question):
        print("正在用新观测更新语义图。", flush=True)
        self.vision = Vision(client, config, question["question"], self.directory)
        captures = (self.directory / "captures.jsonl").read_text().splitlines()
        frames = [json.loads(line) for line in captures[len(self.frames):]]
        self.frames.extend(frames)
        if frames and await self.vision.update(self.map, frames, self.target):
            self.route.pop(0)
        self.save("graph.json", self.map.snapshot())
        self.save("actions.json", self.frames)

    async def query(self, decision, budget):
        frame = self.frames[-1]
        self.target = None
        self.source_step = frame["step"]
        reference = None
        recall = None
        if decision["action"] != "answer":
            print("查询语义图中的历史观测。", flush=True)
            recall = await self.vision.recall(self.map, frame, decision)
        if recall and recall["action"] == "answer":
            self.source_step = int(recall["capture"])
            decision = {**decision, "action": "answer", "answer": recall["answer"], "evidence": recall["evidence"]}
        elif not budget["exhausted"] and decision["action"] != "answer":
            if self.closer_view is None and recall and recall["action"] == "revisit":
                step = int(recall["capture"])
                node, observation = next((n, o) for n, rows in self.map.nodes.items() for o in rows if o["step"] == step)
                self.closer_view = (recall["closer_view"], observation)
                self.route = self.map.route(node)
            if self.closer_view is not None:
                if self.route:
                    hop = self.route[0]
                    self.target = hop["node"]
                    reference = self.map.nodes[self.target][0]
                    goal = f'Return to {reference["landmark"]}. Recognize the approach by {hop["cue"]}.'
                else:
                    goal, reference = self.closer_view
                    self.closer_view = None
                decision = {**decision, "action": "navigate", "navigation_goal": goal,
                            "observation_requirement": "Return a fresh surround at this one waypoint."}
        self.rounds.append({"at_step": frame["step"], "decision": decision, "historical_review": recall,
                            "waypoint": self.target, "reference_step": reference["step"] if reference else None})
        self.save("rounds.json", self.rounds)
        images = []
        if reference is not None:
            images = surround(self.directory, reference, "Historical reference for landmark recognition only")
            images.append(text("The following surround is CURRENT. Select pixels only in the latest current RGB."))
        return decision, images

    def save(self, name, data):
        (self.directory / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")

    def finish(self, result):
        result.update(mode="semantic_graph", step_unit="movement_runs", source_step=self.source_step)
        self.save("result.json", result)
        export_map(self.directory)


async def connect_graph(connect, env, config, task, directory, api_key):
    root = Path(__file__).resolve().parents[1]
    env.update(NAV_ARTIFACTS_DIR=str(directory / "controller"),
               SUPERNAV_PRIMITIVE_TRACE_DIR=str(directory / "primitive-traces"),
               NAV_BRIDGE_AUDIT_TOKEN=secrets.token_urlsafe())
    with (directory / "bridge.log").open("w") as log, subprocess.Popen(
        [sys.executable, "-m", "graph.habitat", str(directory)], cwd=root,
        stdout=subprocess.PIPE, stderr=log, text=True, env=env,
    ) as bridge:
        try:
            env["NAV_BRIDGE_PORT"] = str(int(bridge.stdout.readline()))
            return await connect(config, task, directory, api_key, graph=GraphModule(directory), env=env)
        finally:
            bridge.terminate()


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "OPENEQA"))
    from run import main
    main(["--graph", *sys.argv[1:]])
