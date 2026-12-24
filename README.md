<h1 align="center">Look Before You Answer</h1>
<p align="center"><strong>An Empirical Study of Active Embodied Question Answering</strong></p>
<p align="center">
  Xu Tianzhuo &nbsp;·&nbsp; Haoyi Zhang<br>
  School of Artificial Intelligence, The Chinese University of Hong Kong, Shenzhen
</p>
<p align="center">
  <a href="./assets/C6_System_First_Michael_0354.mp4"><strong>▶ Research video · 3 min 54 s</strong></a>
  &nbsp; · &nbsp; <a href="#results">Results</a>
  &nbsp; · &nbsp; <a href="#reproduction">Reproduction</a>
</p>

**Is the coffee pot full or empty?** From the living room, the agent can see the kitchen, but it cannot see inside the pot. Where should it go next, and how will it know when it has seen enough?

[![Q45 replay. Two agents start together. The agent on the right approaches the kitchen counter and identifies the full coffee pot.](./assets/q45-preview.gif)](./assets/C6_System_First_Michael_0354.mp4)

*Q45 · Same question, same starting pose.* Random targets led to no answer after 20 action segments. The question-guided agent reached the counter and answered “full” after 13. The maps show the routes to the viewer.

[Download the full video](./assets/C6_System_First_Michael_0354.mp4?raw=true) · 1080p MP4 · English narration and captions · 45.5 MiB

| 00:42 | 01:09 | 02:10 | 02:28 | 03:20 |
|:---|:---|:---|:---|:---|
| Choosing a target | Graph memory | Coffee-pot replay | Results | Failure analysis |

## How the agent looks for evidence

We study three decisions in an unfamiliar home. Should the agent move at all? Should the question determine where it goes? Can it use a view it has already seen instead of walking back?

1. **Observe.** A vision–language planner reads the question, the route history and four RGB views from one position. It can answer, abstain or request another view.
2. **Choose a target.** For “coffee pot,” the planner can look for a kitchen counter and select the camera facing it. A navigation module picks a reachable point in that image. A learned local policy moves the agent, and the planner examines the new views.
3. **Remember places.** A sparse semantic graph groups observations by location. Each node stores four views, and edges record how the agent moved between places. The planner can retrieve a past view or use breadth-first search to plan a return route.

We integrated [SuperNav](https://github.com/zju3dv/SuperNav) with [Habitat-GS](https://github.com/zju3dv/habitat-gs) for the exploration loop and added the question-answering controller, graph memory and evaluation protocol.

## Results

We sampled **60 OpenEQA questions across 34 HM3D scenes** with seed 42. All five local systems started each question at the same project-defined pose. The active systems had a budget of 20 action segments. One segment is a run of the same movement, such as several consecutive turns in one direction.

| Local system | What changes | Full scores | Full-score rate | LLM-Match | Mean segments |
|:--|:--|--:|--:|--:|--:|
| G1 · Passive | Answer from the starting views | 8/60 | 13.33% | 24.58 | 0.00 |
| G2 · Random Skill | Sample walkable targets at random | **17/60** | **28.33%** | **40.42** | 13.07 |
| G3 · Question-Guided | Use the question to select targets | 14/60 | 23.33% | 35.00 | 13.27 |
| G4 · Graph Memory | Add retrieval and revisitation to G3 | 14/60 | 23.33% | 31.67 | 13.60 |
| HGR · Matched | Adapt an independent RGB-D hypothesis graph to the same budget | 13/60 | 21.67% | 30.00 | 15.90 |

**Exploration helped.** G2 kept the question-aware planner and randomized only the navigation targets. It earned full credit on 11 questions that G1 missed and lost full credit on two, a net gain of **15 percentage points**.

**The coffee pot was an exception.** Q45 was the only question on which G3 earned full credit and G2 did not. The reverse happened on four questions. Random targets may have exposed the agent to more rooms, but we did not measure spatial coverage directly.

**Memory changed which questions the agent solved.** G4 gained four full scores and lost four relative to G3. The recorded camera height also changed from 1.25 m to 1.00 m, so the comparison cannot isolate the effect of memory.

| Q53 · Reusing a clue | Q44 · Misreading the scene |
|:---|:---|
| ![The agent retrieves an earlier view of the upstairs landing.](./assets/q53-recall.jpg) | ![The same pose shows a red couch on the left and a dining table on the right.](./assets/q44-failure.jpg) |
| G4 retrieved a view of the upstairs landing and correctly placed the laundry room on the second floor. G4 used 4 segments and G3 used 20 for the same answer. | Asked what was in the center of the room with the stairs, G4 chose the dining table. The red couch was already visible in the left view. |

Across the four active systems, **91 of 182 trials below full credit** ended without enough visual evidence. Q44 illustrates a different failure. The evidence was available, but the agent selected the wrong object.

## Reproduction

This repository contains the question inputs, project-defined starting poses, experiment code and configuration templates. The table above summarizes the paper. Trial responses, grades, logs, model weights and credentials stay local.

Each answer receives a grade from 1 to 5 against the OpenEQA reference. Full-score rate is the fraction graded 5. LLM-Match is the mean of `25 × (grade − 1)`. Empty answers and execution failures receive 1. The [dataset provenance](./OPENEQA/source.json) identifies the original release for obtaining reference answers separately.

### Run the navigation experiments

Live experiments require licensed scene assets, a CUDA-capable GPU and access to the hosted planner and navigation skills. You will need your own agent and skill IDs. The hosted resources used in the study are account-specific. The steps below use a fresh working copy. Live inference incurs API charges and may produce different trajectories.

| Directory | Role in the study |
|:--|:--|
| `OPENEQA/` | Frozen question set, planner, question-answering loop and batch runner |
| `graph/` | Location records, historical view retrieval and return routes |
| `SuperNav/` and `habitat-gs/` | External dependencies for the local policy, simulator bridge and cameras |
| `compare/` | Matched HGR adapter and batch runner |

<details>
<summary><strong>1. Prepare the environment, assets and planner</strong></summary>

Use Linux, Conda, NVIDIA drivers, CUDA, OpenGL/EGL and Graphviz. The study used Python 3.12.14, PyTorch 2.5.1+cu121, Habitat-GS 0.3.3 and an RTX 3080. Start from the project root. Check out the pinned external navigation runtime and apply the [study changes](./integration/episode.patch) for the movement budget, camera and body settings, controller and planner interface. The build helper targets CUDA architecture 86. Adjust `CMAKE_CUDA_ARCHITECTURES` for other GPUs.

```bash
git clone https://github.com/zju3dv/SuperNav.git SuperNav
git -C SuperNav checkout --detach c73678b4e9d974888ecde0df109c743f781f45f9
git -C SuperNav apply --unidiff-zero ../integration/episode.patch
bash scripts/fetch-sources.sh habitat
conda env create --prefix "$PWD/env" --file environment.yml
bash scripts/install-habitat-gs.sh
env/bin/python -m pip install "openai==3.52.0" "mcp==1.30.0" "httpx2==2.16.2"
env/bin/python -m pip check
cp -n OPENEQA/config.example.json OPENEQA/config.json
cp -n OPENEQA/config-random.example.json OPENEQA/config-random.json
```

- Obtain the [HM3D](https://aihabitat.org/datasets/hm3d) validation scenes and navigation meshes. Set `scene_root` in both `OPENEQA/config.json` and `OPENEQA/config-random.json` to the directory containing the scene folders.
- Place the [learned executor checkpoint](https://huggingface.co/the0xka1/SuperNav-Learned-Executor) at `checkpoints/learned-executor/ckpt_latest125.pt`.
- Use `OPENEQA/hm3d-questions-only.json` and the frozen `OPENEQA/questions60.json` split. The latter stores the question order and the starting pose for each scene. Using the simulator's default spawn changes the task.
- Configure your own `agent_id` and `skills` references. The reported planner was `gpt-6.1-terra` with high reasoning effort. The first skill selects global navigation targets. G2 samples them at random, while G3 and G4 use the question. The second skill selects a local point for the controller. Replace the example version numbers with the versions in your account. Keep credentials out of version control.
- Set `max_steps` to 20. To reproduce the archived settings, use `sensor_height` of 1.25 for G1–G3 and omit the optional `agent_height` override. G4 uses `sensor_height` of 1.00 and `agent_height` of 1.50. Both templates start with the G1–G3 settings.

</details>

<details>
<summary><strong>2. Run the coffee-pot example and the 60-question study</strong></summary>

Start the policy service and Habitat bridge in one terminal. Leave both running.

```bash
env/bin/python OPENEQA/start_local.py
```

In another Bash terminal, set your API key locally. With the G3 settings above, run Q45 at its [recorded starting pose](./reproduction/q45-start.json).

```bash
read -rsp "OpenAI API key: " OPENAI_API_KEY
export OPENAI_API_KEY
env/bin/python OPENEQA/run.py \
  --question-id 08c5d44c-4500-4c11-a2ca-d2cf924c0b46 \
  --start reproduction/q45-start.json \
  --max-steps 20
```

For the full study, run each group serially. G1 overrides the motion budget to zero. G2 selects `config-random.json`. G3 uses `config.json`.

```bash
env/bin/python OPENEQA/run60.py 1
env/bin/python OPENEQA/run60.py 2
env/bin/python OPENEQA/run60.py 3
```

For G4, change `OPENEQA/config.json` to the G4 heights above, restart the services in the first terminal and run the graph condition.

```bash
env/bin/python OPENEQA/run60.py 4
```

The batch runner resumes completed question IDs under `result/<group>/`. Use a fresh output tree for a new comparison. Inspect `task.json` for the saved pose, `result.json` for the response, and G4's `graph.json`, `rounds.json` and `map.html` for memory use. Grade new answers separately against the references before comparing with the archived table.

</details>

<details>
<summary><strong>3. Run the matched HGR baseline</strong></summary>

Follow the [HGR setup guide](./compare/SETUP.md) to prepare the independent environment, checkpoints, scene root and API access.

Run the first question, then continue in the same new output directory.

```bash
bash compare/scripts/run-matched.sh --start-index 1 --end-index 1 \
  --output compare/results/hgr_reproduction
bash compare/scripts/run-serial-batch.sh --start-index 2 --end-index 60 \
  --output compare/results/hgr_reproduction
```

The adapter retains HGR's RGB-D perception and hypothesis graph. A Habitat geodesic follower executes discrete actions under the shared 20-segment budget.

</details>

## Acknowledgments

This study was conducted for the Fall 2026 Natural Language Processing course at CUHK-Shenzhen, track C6. We thank the authors of [OpenEQA](https://github.com/facebookresearch/open-eqa), [HM3D](https://aihabitat.org/datasets/hm3d), [SuperNav](https://github.com/zju3dv/SuperNav), [Habitat-GS](https://github.com/zju3dv/habitat-gs) and [Hypothesis Graph Refinement](https://github.com/chenpppx/Hypothesis_Graph_Refinement) for their datasets and software.
