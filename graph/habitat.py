"""Standard Habitat bridge with per-primitive RGB recording for the graph."""
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import magnum as mn
from supernav.backends.habitat.adapter import HabitatAdapter
from supernav.backends.habitat.simulator import sdk
from supernav.backends.habitat.simulator.configuration import make_configuration, make_simulator
from supernav.backends.habitat import http_server

VIEWS = ("front", "right", "back", "left")


class GraphHabitat(HabitatAdapter):
    def __init__(self, directory):
        super().__init__()
        self.directory = Path(directory)

    def _default_simulator_factory(self, settings):
        config = make_configuration(settings)
        agent = config.agents[settings["default_agent"]]
        specs = list(agent.sensor_specifications)
        front = next(s for s in specs if s.uuid == "color_sensor")
        for index, view in enumerate(VIEWS[1:], 1):
            side = sdk.CameraSensorSpec()
            for field in ("sensor_type", "sensor_subtype", "resolution", "hfov", "position", "near", "far"):
                setattr(side, field, getattr(front, field))
            side.uuid = view
            side.orientation = mn.Vector3(0, -index * math.pi / 2, 0)
            specs.append(side)
        agent.sensor_specifications = specs
        return make_simulator(config)

    def _init_scene(self, session_id, payload):
        body = super()._init_scene(session_id, payload)
        session = self.navigation_session(body["session_id"])
        self.last_position = self.agent_position(session).copy()
        self.capture(session, "start", False)
        return body

    def _record_pose(self, session):
        super()._record_pose(session)
        position = self.agent_position(session).copy()
        self.capture(session, session.last_action, np.linalg.norm(position - self.last_position) > 1e-5)
        self.last_position = position

    def capture(self, session, action, moved):
        step = session.step_count
        rgb = self.sensor_observations(session)
        folder = self.directory / "rgb" / f"{step:02d}"
        folder.mkdir(parents=True)
        for view, sensor in zip(VIEWS, ("color_sensor", *VIEWS[1:])):
            Image.fromarray(np.ascontiguousarray(rgb[sensor][:, :, :3])).save(folder / f"{view}.png")
        frame = {"step": step, "action": action, "moved": bool(moved), "rgb": str(folder.relative_to(self.directory))}
        with (self.directory / "captures.jsonl").open("a") as log:
            log.write(json.dumps(frame) + "\n")


if __name__ == "__main__":
    import sys
    from http.server import HTTPServer
    from os import environ

    adapter = GraphHabitat(Path(sys.argv[1]))
    handler = http_server.build_handler(adapter, http_server.LOGGER, False, 0, environ["NAV_BRIDGE_AUDIT_TOKEN"])
    with HTTPServer(("127.0.0.1", 0), handler) as server:
        adapter.bridge_host, adapter.bridge_port = server.server_address
        print(adapter.bridge_port, flush=True)
        server.serve_forever()
