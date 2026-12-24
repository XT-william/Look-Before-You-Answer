"""Sparse visited places, observed entrances and traversed edges for one question."""
from collections import deque


class SemanticGraph:
    def __init__(self):
        self.nodes = {}
        self.edges = []
        self.frontiers = {}
        self.current = None
        self.last_step = 0

    def update(self, frames, notes, arrived=None):
        # A station consists of the arrival frame and subsequent in-place observations.
        stations = []
        for f in frames:
            if not stations or f["moved"]:
                stations.append([])
            stations[-1].append(f)
        for index, group in enumerate(stations):
            first, *rest = group
            observations = [{**f, **notes[str(f["step"])]} for f in group]
            endpoint = index == len(stations) - 1
            junction = any(o["kind"] != "transit" or o["evidence"] or o["entrances"] for o in observations)
            corner = any(f["action"].startswith("turn_") for f in rest)
            if first["moved"] and not (endpoint or junction or corner):
                continue
            source = self.current
            if first["moved"] or source is None:
                self.current = arrived if endpoint and arrived is not None else first["step"]
                departure_step = self.last_step
                self.last_step = first["step"]
                node = self.nodes.setdefault(self.current, [])
                if source is not None:
                    self.edges.append({"from": source, "to": self.current, "start_step": departure_step,
                                       "end_step": first["step"], "actions": first["step"] - departure_step,
                                       "reverse_cue": observations[0]["reverse_cue"]})
            else:
                node = self.nodes[source]
            node.extend(observations)
            for obs in observations:
                for n, entrance in enumerate(obs["entrances"]):
                    self.frontiers[f'{obs["step"]}.{n}'] = {
                        "view": entrance["view"], "clue": entrance["clue"], "node": self.current,
                        "step": obs["step"], "state": "entered" if entrance["entered_later"] else "open"}

    def route(self, target):
        # Prefer the recorded outbound edges in reverse order.
        queue = deque([(self.current, [])])
        seen = {self.current}
        while queue:
            node, path = queue.popleft()
            if node == target:
                return path
            for edge in reversed(self.edges):
                if node not in (edge["from"], edge["to"]):
                    continue
                reverse = node == edge["to"]
                other = edge["from"] if reverse else edge["to"]
                if other in seen:
                    continue
                seen.add(other)
                cue = edge["reverse_cue"] if reverse else self.nodes[other][0]["landmark"]
                queue.append((other, path + [{"node": other, "cue": cue}]))
        raise KeyError(target)

    def snapshot(self):
        return {"current": self.current, "nodes": self.nodes, "edges": self.edges, "frontiers": self.frontiers}
