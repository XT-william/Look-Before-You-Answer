"""Real Habitat actions for HGR's waypoint proposals; isolated from upstream source."""
import copy
import json
import math

import habitat_sim
import numpy as np
import quaternion
from habitat_sim.utils.common import quat_to_coeffs

from movement_budget import MovementBudget
import src.scene_aeqa as scene_module
from src.tsdf_planner import TSDFPlanner


def configure_actions(config):
    agent = config.agents[0]
    agent.height = 1.5
    agent.radius = 0.1
    for name, amount in (("move_forward", 0.25), ("move_backward", 0.25),
                         ("turn_left", 10.0), ("turn_right", 10.0)):
        agent.action_space[name] = habitat_sim.agent.ActionSpec(
            name, habitat_sim.agent.ActuationSpec(amount=amount))
    config.sim_cfg.allow_sliding = True
    return config


def install_scene_configuration():
    for name in ("make_simple_cfg", "make_semantic_cfg"):
        original = getattr(scene_module, name)
        def factory(settings, original=original):
            return configure_actions(original(settings))
        setattr(scene_module, name, factory)


def yaw_of(state):
    forward = quaternion.rotate_vectors(state.rotation, [0.0, 0.0, -1.0])
    return math.atan2(-float(forward[0]), -float(forward[2]))


class MatchedScene(scene_module.Scene):
    """Render the HGR view sweep at the current position, preserving the physical body pose."""
    def initialize_pose(self, question):
        state = habitat_sim.AgentState()
        state.position = question["position"]
        state.rotation = quaternion.quaternion(*question["rotation"])
        self.agent.set_state(state)
        actual = self.agent.get_state()
        assert np.allclose(actual.position, question["position"], atol=1e-6)
        assert abs(np.dot(quaternion.as_float_array(actual.rotation), question["rotation"])) > 1 - 1e-6

    def get_observation(self, pts, angle):
        saved = self.agent.get_state()
        assert np.allclose(pts, saved.position, atol=1e-5), "Observation cannot teleport the physical agent"
        try:
            return super().get_observation(pts, angle)
        finally:
            self.agent.set_state(saved, reset_sensors=False, infer_sensor_states=False)

    def get_frontier_observation(self, pts, view_dir, camera_tilt=0.0):
        saved = self.agent.get_state()
        assert np.allclose(pts, saved.position, atol=1e-5), "Frontier image must be taken at current position"
        try:
            return super().get_frontier_observation(pts, view_dir, camera_tilt)
        finally:
            self.agent.set_state(saved, reset_sensors=False, infer_sensor_states=False)


class MotionFailure(RuntimeError):
    pass


class ActionExecutor:
    def __init__(self, simulator, directory, limit=20):
        self.sim = simulator
        self.agent = simulator.get_agent(0)
        self.directory = directory
        self.budget = MovementBudget(limit)
        self.limit = limit
        self.events = []
        self.route = []
        self.collisions = 0
        self.path_length = 0.0
        self.goal_radius = 0.1875  # Habitat follower default: 0.75 * 0.25 m.
        self.follower = habitat_sim.GreedyGeodesicFollower(
            simulator.pathfinder, self.agent, goal_radius=self.goal_radius,
            fix_thrashing=False)
        self.record("start")

    def record(self, action, collided=False):
        state = self.agent.get_state()
        event = dict(action=action, step_count=len(self.events),
                     position=state.position.tolist(),
                     rotation_xyzw=quat_to_coeffs(state.rotation).tolist(),
                     collided=bool(collided), remaining_runs=self.budget.remaining_runs)
        self.events.append(event)
        with (self.directory / "primitive-trace.jsonl").open("a") as f:
            f.write(json.dumps(event) + "\n")

    def step(self, action):
        if not self.budget.allows_action(action):
            with (self.directory / "blocked-actions.jsonl").open("a") as f:
                f.write(json.dumps(dict(action=action, primitive_steps=len(self.events)-1,
                                       reason="movement_budget_exhausted")) + "\n")
            return False
        before = self.agent.get_state().position.copy()
        obs = self.sim.step(action)
        self.budget.record_action(action)
        collided = bool(obs.get("collided", False))
        after = self.agent.get_state().position
        distance = float(np.linalg.norm((after-before)[[0, 2]]))
        self.path_length += distance
        self.collisions += int(collided)
        if not self.route or self.route[-1]["action"] != action:
            self.route.append(dict(action=action, primitive_steps=0, distance_m=0.0))
        self.route[-1]["primitive_steps"] += 1
        self.route[-1]["distance_m"] += distance
        if action.startswith("turn_"):
            self.route[-1]["degrees"] = 10 * self.route[-1]["primitive_steps"]
        self.record(action, collided)
        if collided:
            raise MotionFailure("Collision during real Habitat execution; no recovery or teleport applied")
        return True

    def follow(self, goal, final_yaw):
        goal = np.asarray(goal, dtype=np.float32)
        if not self.sim.pathfinder.is_navigable(goal):
            raise MotionFailure(f"HGR proposed a non-navigable waypoint: {goal.tolist()}")
        try:
            actions = self.follower.find_path(goal)
        except habitat_sim.errors.GreedyFollowerError as exc:
            raise MotionFailure("Habitat could not execute the HGR waypoint") from exc
        for action in actions:
            if action is None:
                break
            if not self.step(action):
                return False
        path = habitat_sim.ShortestPath()
        path.requested_start = self.agent.get_state().position
        path.requested_end = goal
        if not self.sim.pathfinder.find_path(path) or path.geodesic_distance > self.goal_radius + 1e-4:
            raise MotionFailure("Executed path did not reach the proposed waypoint")
        difference = math.atan2(math.sin(final_yaw-yaw_of(self.agent.get_state())),
                                math.cos(final_yaw-yaw_of(self.agent.get_state())))
        n_turns = int(math.floor(abs(difference) / math.radians(10) + 0.5))
        action = "turn_left" if difference > 0 else "turn_right"
        for _ in range(n_turns):
            if not self.step(action):
                return False
        return True

    def summary(self):
        return dict(step_unit="movement_runs", step_budget=self.limit,
                    steps_used=len(self.route), primitive_steps=len(self.events)-1,
                    remaining_runs=self.budget.remaining_runs,
                    budget_exhausted=self.budget.budget_exhausted,
                    route=self.route, collisions=self.collisions, path_length_m=self.path_length)


class MatchedPlanner(TSDFPlanner):
    executor = None

    def agent_step(self, *args, **kwargs):
        # Use the original policy to propose a waypoint. Its speculative map/target
        # bookkeeping must be undone until real execution establishes the actual pose.
        explored = self._explore_vol_cpu.copy()
        target, maximum = copy.deepcopy(self.target_point), self.max_point
        try:
            proposed = super().agent_step(*args, **kwargs)
        finally:
            self._explore_vol_cpu[:] = explored
            self.target_point, self.max_point = target, maximum
        if proposed[0] is None:
            raise MotionFailure("HGR failed to propose its next waypoint")
        reached = self.executor.follow(proposed[0], proposed[1])
        actual = self.executor.agent.get_state()
        pts, yaw = actual.position.copy(), yaw_of(actual)
        voxel = self.habitat2voxel(pts)[:2]
        target_arrived = bool(reached and proposed[5])
        near = np.argwhere(self.unoccupied)
        near = near[np.linalg.norm(near - voxel, axis=1) < kwargs["cfg"].surrounding_explored_radius / self._voxel_size]
        self._explore_vol_cpu[near[:, 0], near[:, 1], :] = 1
        if target_arrived:
            self.max_point, self.target_point = None, None
        return pts, yaw, voxel, None, None, target_arrived
