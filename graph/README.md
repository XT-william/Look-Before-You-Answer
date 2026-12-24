# 第四组 · 稀疏语义图问答

复现 G4 时，在 `OPENEQA/config.json` 中设置 `sensor_height` 为 `1.00`、`agent_height` 为 `1.50`、`max_steps` 为 `20`。

在项目根目录启动 OpenEQA 原有的本地服务，一次启动可供两种模式使用。

```bash
env/bin/python OPENEQA/start_local.py
```

第二个终端使用同一个入口。添加 `--graph` 开启语义图，省略即走原实验。沿用第三组的模型、v1 Skills、MCP 工具、导航子任务和计步方式。开启后会为本题启动一个记录四向 RGB 的 Habitat bridge，复用同一个 NoMaD 服务；整道题只初始化一次 Habitat 会话。

```bash
env/bin/python OPENEQA/run.py --graph \
  --question-id 08c5d44c-4500-4c11-a2ca-d2cf924c0b46 \
  --start reproduction/q45-start.json
```

旧命令 `env/bin/python -m graph.run` 等同于在原入口加 `--graph`。若只运行第四组，也可沿用 `./start-policy.sh` 启动 NoMaD。

单题默认输出到 `graph/runs/<时间戳>/`。起点和每个实际动作完成后的四向 RGB 原图位于 `rgb/`。四个相机共用同一位置，取景消耗 0 个动作。探索、对齐、碰撞恢复和回程共用 20 个合并动作段。连续相同动作跨调用只计 1 步，第 20 段可以继续，尝试切换到第 21 段时停止。

`graph.json` 保存观察节点、路段和前沿。节点中的 step 可定位原图。边的动作数取两个节点到达时的真实步号差，同位置转向追加到节点。每段结束后，外壳用沿途画面更新图，再判断当前画面、检索历史原图。回程每次选一个已走过的相邻路标，使用最新画面选点，获得新画面后确认是否到站。`rounds.json` 保存检索、回程目标、选点和控制器状态；`actions.json` 和 `primitive-traces/` 保存动作记录；`result.json` 保存回答、证据来源帧号、合并步数 `steps_used` 和底层动作数 `primitive_steps`。

每次完成后可直接打开运行目录中的 `map.html`。点击「答案证据」或「结束位置」跳到对应原图。点击图上的地点或虚线入口查看观测，用步号切换同一位置的画面。边上的步数来自实际动作，橙色标记回程期间发生的移动。图中的距离仅用于排版。

已有第四组结果可在项目根目录执行以下命令补生成。导出使用本机 Graphviz 的 `dot`；打开页面只需要浏览器。复制整个运行目录即可离线查看。

```bash
env/bin/python -m graph.export_map graph/runs/运行目录名
```

图结构借鉴 WildOS 的已访问地点、可通行连接和探索前沿。本模式通过本题 RGB 和实际动作建立这些记录。[WildOS 项目](https://leggedrobotics.github.io/wildos/)
