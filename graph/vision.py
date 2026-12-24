"""Visual graph updates and retrieval for the OpenEQA question planner."""
import base64
import io
import json

from PIL import Image
VIEWS = ("front", "right", "back", "left")

STRING = {"type": "string"}
BOOL = {"type": "boolean"}


def obj(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def choices(values):
    return {"type": "string", "enum": list(values)}


def array(items):
    return {"type": "array", "items": items}


def references(keys):
    return array(choices(keys)) if keys else {**array(STRING), "maxItems": 0}


def text(value):
    return {"type": "input_text", "text": value}


def surround(root, frame, label, *, preview=False):
    content = [text(f'{label}, capture {frame["step"]}, in order: front, right, back, left.')]
    for view in VIEWS:
        path = root / frame["rgb"] / f"{view}.png"
        with Image.open(path) as image:
            if preview:
                image.thumbnail((256, 192))
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=75 if preview else 90)
        encoded = base64.b64encode(buffer.getvalue()).decode()
        content.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{encoded}"})
    return content


class Vision:
    def __init__(self, client, config, question, directory):
        self.client = client
        self.config = config
        self.question = question
        self.directory = directory

    async def ask(self, name, instruction, content, schema):
        response = await self.client.responses.create(
            model=self.config["model"], reasoning={"effort": self.config["reasoning_effort"]},
            instructions=instruction, input=[{"role": "user", "content": [text(self.question), *content]}],
            text={"format": {"type": "json_schema", "name": name, "strict": True, "schema": schema}})
        return json.loads(response.output_text)

    async def update(self, graph, frames, target):
        content = [text(json.dumps(graph.snapshot()))]
        if graph.current is not None:
            content += surround(self.directory, graph.nodes[graph.current][-1], "Departure", preview=True)
        if target is not None:
            content += surround(self.directory, graph.nodes[target][0], "Historical waypoint to recognize")
        for f in frames:
            content += surround(self.directory, f, f'Observed after {f["action"]}, translated={f["moved"]}', preview=True)
        note = obj(kind=choices(["doorway", "corner", "evidence", "transit"]), landmark=STRING,
                   evidence=STRING, reverse_cue=STRING,
                   entrances=array(obj(view=choices(VIEWS), clue=STRING, entered_later=BOOL)))
        open_ids = [key for key, f in graph.frontiers.items() if f["state"] == "open"]
        schema = obj(notes=obj(**{str(f["step"]): note for f in frames}),
                     arrived=BOOL, entered=references(open_ids))
        update = await self.ask("map_update",
            "Annotate each actual surround in chronological order. Record identifiable landmarks and visible "
            "question evidence, including what is obscured; empty evidence for unrelated views. Identify "
            "doorways and corners where a traveler should stop on return. For reverse_cue describe the visible "
            "doorway/turn leading BACK toward the previous retained place. List distinguishable visible unentered "
            "entrances with view and clue, recording a new entrance only on first sight. Mark entered_later "
            "if a new entrance is crossed later in this sequence. For previously recorded entrances, list "
            "the open IDs actually crossed under entered. Seeing or approaching is insufficient. Set arrived true "
            "only when the final surround matches the historical waypoint location, not merely when it is visible.",
            content, schema)
        reached = target is not None and update["arrived"] and any(f["moved"] for f in frames)
        graph.update(frames, update["notes"], arrived=target if reached else None)
        for key in update["entered"]:
            graph.frontiers[key]["state"] = "entered"
        return reached

    async def recall(self, graph, current, decision):
        observations = {str(o["step"]): o for rows in graph.nodes.values() for o in rows
                        if o["step"] != current["step"]}
        if not observations:
            return None
        search = await self.ask("graph_query",
            "Select the single historical capture most relevant to the missing evidence, including a visible "
            "entrance worth revisiting. Choose none if no historical capture is relevant.",
            [text(json.dumps(decision)), text(json.dumps(graph.snapshot()))],
            obj(capture=choices([*observations, "none"])))
        key = search["capture"]
        if key == "none":
            return None
        print(f"复查历史观测 {key} 的四向原图。", flush=True)
        return await self.ask("read_original",
            "Use these four views to answer if the evidence is clear. Choose revisit when a clue needs "
            "a closer photograph. Otherwise choose explore. Name the visible evidence.",
            surround(self.directory, observations[key], "Historical original"),
            obj(action=choices(["answer", "revisit", "explore"]), capture=choices([key]),
                answer=STRING, evidence=STRING, closer_view=STRING))
