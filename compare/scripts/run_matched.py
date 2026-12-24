"""HGR comparison using the completed experiment's questions, poses and movement budget."""
import argparse
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import random
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "Hypothesis_Graph_Refinement"
sys.path.insert(0, str(REPO))
os.environ["HABITAT_SIM_LOG"] = "quiet"
os.environ["MAGNUM_LOG"] = "quiet"
for variable, name in (("CUDA_CACHE_PATH", "cuda"), ("__GL_SHADER_DISK_CACHE_PATH", "nvidia_gl"),
                       ("TORCH_EXTENSIONS_DIR", "torch_extensions"), ("TRITON_CACHE_DIR", "triton")):
    location = ROOT / "cache" / name
    location.mkdir(parents=True, exist_ok=True)
    os.environ[variable] = str(location)

import numpy as np
import torch
import clip
import open_clip
from PIL import Image
from omegaconf import OmegaConf
from ultralytics import SAM, YOLOWorld

from matched_api import ResponsesAPI
from matched_motion import MatchedScene, MatchedPlanner, ActionExecutor, MotionFailure, install_scene_configuration, yaw_of
from src.geom import get_cam_intr, get_scene_bnds
from src.habitat import pose_habitat_to_tsdf
from src.tsdf_planner import Frontier, SnapShot
from src.semantic_critic import SemanticCritic
from src.query_vlm_aeqa import query_vlm_for_response
from src.query_vlm_hypothesis import infer_room_type_from_objects, verify_hypothesis_node_arrival
from src.eval_utils_gpt_aeqa import encode_tensor2base64
from src.utils import resize_image


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def observe(scene, planner, cfg, directory, cycle):
    actual = scene.agent.get_state()
    pts, angle = actual.position.copy(), yaw_of(actual)
    extra = cfg.extra_view_phase_2 if cycle == 0 else cfg.extra_view_phase_1
    increment = np.deg2rad(cfg.extra_view_angle_deg_phase_2 if cycle == 0 else cfg.extra_view_angle_deg_phase_1)
    angles = [angle + increment * (i-(1+extra)//2) for i in range(1+extra)]
    angles.append(angles.pop((1+extra)//2))
    intr = get_cam_intr(cfg.hfov, cfg.img_height, cfg.img_width)
    views, added_ids = [], []
    for view, yaw in enumerate(angles):
        obs, pose = scene.get_observation(pts, yaw)
        rgb, depth = obs["color_sensor"], obs["depth_sensor"]
        name = f"{cycle}-view_{view}.png"
        frame_index = cycle * len(angles) + view  # Preserve upstream cleanup schedule.
        with torch.no_grad():
            _, added, _ = scene.update_scene_graph(
                image_rgb=rgb[..., :3], depth=depth, intrinsics=intr, cam_pos=pose,
                pts=pts, pts_voxel=planner.habitat2voxel(pts), img_path=name,
                frame_idx=frame_index, target_obj_mask=None)
            image = resize_image(rgb, cfg.prompt_h, cfg.prompt_w)
            scene.all_observations[name] = image
            views.append(image)
            added_ids.extend(added)
            Image.fromarray(image).save(directory / "observations" / name)
            scene.periodic_cleanup_objects(frame_idx=frame_index, pts=pts)
            planner.integrate(color_im=rgb, depth_im=depth, cam_intr=intr,
                              cam_pose=pose_habitat_to_tsdf(pose), obs_weight=1.0,
                              margin_h=int(cfg.margin_h_ratio*cfg.img_height),
                              margin_w=int(cfg.margin_w_ratio*cfg.img_width),
                              explored_depth=cfg.explored_depth)
    included = {i for i in added_ids if i in scene.objects}
    included.update(i for i, obj in scene.objects.items()
                    if np.linalg.norm(obj["bbox"].center[[0, 2]]-pts[[0, 2]]) < cfg.scene_graph.obj_include_dist+0.5)
    scene.update_snapshots(obj_ids=included, min_detection=cfg.min_detection)
    for snapshot in scene.snapshots.values():
        names = [scene.objects[i]["class_name"] for i in snapshot.cluster if i in scene.objects]
        planner.update_observation_history(snapshot, infer_room_type_from_objects(names))
    with (directory / "observations.jsonl").open("a") as f:
        f.write(json.dumps(dict(cycle=cycle, position=pts.tolist(), yaw=angle,
                               objects=len(scene.objects), snapshots=len(scene.snapshots),
                               views=len(views))) + "\n")
    return pts, angle, views, rgb, depth, [scene.objects[i]["class_name"] for i in included]


def final_answer(api, question, scene, views):
    contents = [("Question: " + question,)]
    for key, snapshot in scene.snapshots.items():
        contents.append(("Stored observed snapshot", encode_tensor2base64(scene.all_observations[key])))
    for image in views:
        contents.append(("Current view after movement stopped", encode_tensor2base64(image)))
    response = api.call(
        'The movement budget has ended. Answer the question from the actual images. '
        'Give the most likely concise English answer from even partial visual clues. '
        'Use unanswerable only if no relevant clue is visible. Return only JSON with '
        '"status" ("answer" or "unanswerable"), "answer", and "evidence".', contents)
    payload = json.loads(response.strip().removeprefix("```json").removesuffix("```").strip())
    assert payload["status"] in ("answer", "unanswerable")
    if payload["status"] == "unanswerable":
        payload["answer"] = ""
    assert isinstance(payload["answer"], str)
    return payload


def episode(question, cfg, models, directory, api, local_check=False):
    directory.mkdir()
    (directory / "observations").mkdir()
    (directory / "frontiers").mkdir()
    save(directory / "question.json", question)
    OmegaConf.save(cfg, directory / "config.yaml")
    if api:
        api.begin_episode(directory)
        save(directory / "api-config-public.json", api.public_config)
    scene, executor = None, None
    started = time.monotonic()
    try:
        scene = MatchedScene(question["episode_history"], cfg,
                             OmegaConf.load(cfg.concept_graph_config_path), *models)
        scene.initialize_pose(question)
        executor = ActionExecutor(scene.simulator, directory)
        pts = scene.agent.get_state().position
        if not scene.pathfinder.is_navigable(pts):
            raise MotionFailure("Matched initial position is not navigable; no position repair applied")
        planner = MatchedPlanner(
            vol_bnds=get_scene_bnds(scene.pathfinder, floor_height=pts[1])[0],
            voxel_size=cfg.tsdf_grid_size, floor_height=pts[1], floor_height_offset=0,
            pts_init=pts, init_clearance=cfg.init_clearance*2, save_visualization=False,
            hypothesis_graph_cfg=OmegaConf.to_container(cfg.hypothesis, resolve=True))
        planner.executor = executor
        critic = SemanticCritic(OmegaConf.to_container(cfg.hypothesis, resolve=True), planner.hypothesis_graph)
        critic.set_clip_model(models[2], models[3])
        pending, cycle, selected_answer = None, 0, None
        while True:
            pts, angle, views, rgb, depth, detected = observe(scene, planner, cfg, directory, cycle)
            if local_check:
                result = dict(status="local_check_passed", answer="", objects=len(scene.objects),
                              snapshots=len(scene.snapshots), api_calls=0)
                break
            if pending is not None:
                # Verify at the measured arrival pose using fresh perception, not pre-move images.
                verification = verify_hypothesis_node_arrival(pending, scene, planner, critic, rgb, depth, detected)
                api.check()
                if verification.get("is_falsified", False):
                    if cfg.hypothesis.get("enable_cascade_deletion", True):
                        planner.hypothesis_graph.prune_falsified_nodes()
                    elif cfg.hypothesis.get("enable_local_delete_only", False):
                        node_id = verification.get("hypothesis_node_id")
                        if node_id and node_id in planner.hypothesis_graph.nodes:
                            planner.hypothesis_graph._remove_node(node_id)
                save(directory / f"verification-{cycle}.json", verification)
                pending = None
            if executor.budget.budget_exhausted:
                result = final_answer(api, question["question"], scene, views)
                result["termination"] = "movement_budget_exhausted"
                break
            updated = planner.update_frontier_map(
                pts=pts, cfg=cfg.planner, scene=scene, cnt_step=cycle,
                save_frontier_image=True, eps_frontier_dir=str(directory / "frontiers"),
                prompt_img_size=(cfg.prompt_h, cfg.prompt_w))
            api.check()
            if not updated:
                raise RuntimeError("HGR frontier update failed")
            if cfg.choose_every_step and isinstance(planner.max_point, Frontier):
                planner.max_point, planner.target_point = None, None
            if planner.max_point is None and planner.target_point is None:
                response = query_vlm_for_response(question["question"], scene, planner, views, cfg, verbose=True)
                api.check()
                if response is None:
                    raise RuntimeError("HGR returned no valid snapshot/frontier choice")
                choice, selected_answer, _ = response
                if not planner.set_next_navigation_point(choice=choice, pts=pts, objects=scene.objects,
                                                         cfg=cfg.planner, pathfinder=scene.pathfinder,
                                                         random_position=False):
                    raise RuntimeError("HGR could not set the chosen navigation target")
            else:
                choice = planner.max_point
            before = len(executor.events)
            values = planner.agent_step(pts=pts, angle=angle, objects=scene.objects,
                                       snapshots=scene.snapshots, pathfinder=scene.pathfinder,
                                       cfg=cfg.planner, path_points=None, save_visualization=False)
            arrived = values[5]
            save(directory / f"cycle-{cycle}.json", dict(
                cycle=cycle, choice_type=type(choice).__name__, response=selected_answer,
                target_arrived=arrived, position=values[0].tolist(),
                hypothesis_graph=planner.get_hypothesis_graph_statistics(), **executor.summary()))
            scene.sanity_check(cfg)
            if isinstance(choice, SnapShot) and arrived:
                result = dict(status="answer", answer=selected_answer, termination="snapshot_arrived")
                break
            if isinstance(choice, Frontier) and arrived:
                pending = choice
            if len(executor.events) == before and not arrived and not executor.budget.budget_exhausted:
                raise MotionFailure("HGR made no physical progress; episode stopped without inventing movement")
            cycle += 1
            logging.info("Question %s: %d/%d movement runs, %d primitives, cycle %d",
                         question["sample_index"], len(executor.route), executor.limit,
                         len(executor.events)-1, cycle)
        result.update(question_id=question["question_id"], question=question["question"],
                      sample_index=question["sample_index"], elapsed_seconds=time.monotonic()-started,
                      **executor.summary())
        save(directory / ("local-check.json" if local_check else "result.json"), result)
        return result
    except Exception as exc:
        save(directory / "failure.json", dict(question_id=question["question_id"],
                                               error_type=type(exc).__name__, error=str(exc),
                                               movement=executor.summary() if executor else None))
        raise
    finally:
        if scene is not None:
            scene.simulator.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--api-config", type=Path, default=ROOT / "configs/api.json")
    parser.add_argument("--start-index", type=int, default=1)
    parser.add_argument("--end-index", type=int, default=60)
    parser.add_argument("--local-check", action="store_true")
    args = parser.parse_args()
    output, api_config = args.output.resolve(), args.api_config.resolve()
    api = None if args.local_check else ResponsesAPI(api_config)
    questions = json.loads((ROOT / "configs/questions60-matched.json").read_text())
    assert 1 <= args.start_index <= args.end_index <= len(questions)
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(REPO)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    install_scene_configuration()
    if api:
        api.install()
    cfg = OmegaConf.load(REPO / "cfg/eval_aeqa.yaml")
    cfg.camera_height = 1.0
    cfg.agent_height = 1.5
    cfg.movement_runs = 20
    del cfg.num_step  # The comparison is not capped by a number of exploration cycles.
    scene_root = os.environ.get("HM3D_ROOT")
    if not scene_root:
        study_config = ROOT.parent / "OPENEQA" / "config.json"
        if not study_config.is_file():
            raise ValueError("Set HM3D_ROOT to the directory containing the HM3D scenes")
        scene_root = json.loads(study_config.read_text())["scene_root"]
    cfg.scene_data_path = str(Path(scene_root).expanduser().resolve())
    cfg.scene_dataset_config_path = str(Path(cfg.scene_data_path) / "hm3d_annotated_basis.scene_dataset_config.json")
    cfg.concept_graph_config_path = str(REPO / "cfg/concept_graph_default.yaml")
    cfg.yolo_model_name = str(ROOT / "checkpoints/yolov8x-world.pt")
    cfg.sam_model_name = str(ROOT / "checkpoints/sam_l.pt")
    cfg.questions_list_path = str(ROOT / "configs/questions60-matched.json")
    cfg.save_visualization = False
    OmegaConf.save(cfg, output / "effective-config.yaml")
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    assert torch.cuda.is_available()
    detector = YOLOWorld(cfg.yolo_model_name)
    detector.model.clip_model = clip.load("ViT-B/32", download_root=str(ROOT / "cache/clip"))[0]
    sam = SAM(cfg.sam_model_name)
    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", str(ROOT / "checkpoints/open_clip_pytorch_model.bin"))
    models = (detector, sam, clip_model, preprocess, open_clip.get_tokenizer("ViT-B-32"))
    for question in questions[args.start_index-1:args.end_index]:
        directory = output / f"{question['sample_index']:02d}-{question['question_id']}"
        if directory.exists():
            raise FileExistsError(f"Output already exists; choose a new directory or explicit start index: {directory}")
        logging.info("Starting matched question %s: %s", question["sample_index"], question["question"])
        result = episode(question, cfg, models, directory, api, args.local_check)
        logging.info("Finished: %s", result)
    save(output / "batch-status.json", dict(status="completed", start_index=args.start_index,
                                            end_index=args.end_index, local_check=args.local_check))


if __name__ == "__main__":
    main()
