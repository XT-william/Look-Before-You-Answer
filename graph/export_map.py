"""Export a completed graph-mode run as a portable, offline HTML viewer."""
import argparse
import json
from pathlib import Path
import subprocess

KINDS = {"doorway": "门口", "corner": "转角", "evidence": "证据", "transit": "途经位置"}
VIEWS = {"front": "前", "right": "右", "back": "后", "left": "左"}


def dot_string(value):
    return json.dumps(str(value), ensure_ascii=False)


def topology(graph, rounds, result):
    lines = ['digraph map {',
             'graph [bgcolor="transparent", rankdir=TB, nodesep=0.32, ranksep=0.38, pad=0.16];',
             'node [fontname="sans-serif", fontsize=11, shape=box, style="rounded,filled", '
             'color="#9eb3ac", fillcolor="white", fontcolor="#183b32", margin="0.16,0.10"];',
             'edge [fontname="sans-serif", fontsize=10, color="#48685e", fontcolor="#37554c", arrowsize=0.65];']
    for node, observations in graph["nodes"].items():
        first = observations[0]
        roles = []
        if first["step"] == 0:
            roles.append("起点")
        if int(node) == graph["current"]:
            roles.append("结束位置")
        source = next((o for o in observations if o["step"] == result["source_step"]), None)
        if source and result["status"] == "answer":
            roles.append("答案证据")
        kinds = list(dict.fromkeys(KINDS[o["kind"]] for o in observations if o["kind"] != "transit"))
        label = " · ".join(roles + kinds) or KINDS["transit"]
        landmark = first["landmark"]
        short_name = landmark if len(landmark) <= 32 else landmark[:31] + "…"
        label = dot_string(f'{label}\n{short_name}')
        lines.append(f'n{node} [id="place-{node}", label={label}, tooltip={dot_string(landmark)}, '
                     f'URL="#step-{first["step"]}"];')

    # A recorded edge may span an in-place turn and a later navigation round.
    returns = {step for previous, following in zip(rounds, rounds[1:])
               if previous.get("waypoint") is not None
               for step in range(previous["at_step"] + 1, following["at_step"] + 1)}
    for edge in graph["edges"]:
        count = edge["actions"]
        back = sum(s in returns for s in range(edge["start_step"] + 1, edge["end_step"] + 1))
        label = f"{count} 个底层动作"
        if 0 < back < count:
            label += f"（回程 {back}）"
        style = 'color="#a34c21", fontcolor="#92411d", penwidth=2' if back else ""
        lines.append(f'n{edge["from"]} -> n{edge["to"]} [label={dot_string(label)}, '
                     f'tooltip={dot_string(edge["reverse_cue"])}, {style}];')
    for i, frontier in enumerate(graph["frontiers"].values()):
        if frontier["state"] == "open":
            label = VIEWS[frontier["view"]] + "视图入口"
            lines.append(f'f{i} [label={dot_string(label)}, style="rounded,dashed", '
                         f'tooltip={dot_string(frontier["clue"])}, URL="#step-{frontier["step"]}"];')
            lines.append(f'n{frontier["node"]} -> f{i} [style=dashed, color="#82988f", arrowhead=none];')
    lines.append("}")
    svg = subprocess.run(["dot", "-Tsvg"], input="\n".join(lines), text=True,
                         check=True, capture_output=True).stdout
    return svg[svg.index("<svg"):]


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OpenEQA · 语义地图</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f1;color:#20392f;font:15px/1.55 "Source Sans 3",system-ui,sans-serif}
main{max-width:1440px;margin:auto;padding:clamp(16px,3vw,44px)}h1,h2,h3,p{margin:0}h1{font-size:clamp(22px,2.5vw,36px);line-height:1.28}
h2{font-size:19px}h3{font-size:14px;margin-top:12px}header{margin-bottom:20px}.summary{margin:12px 0 6px;font-size:18px}
#reason,#landmark,#evidence,#entrances{overflow-wrap:anywhere}.controls,.legend{display:flex;gap:10px 16px;align-items:center;flex-wrap:wrap}
.controls{margin-top:12px}a{color:#135e4b}.controls a,select{padding:3px 9px;border:1px solid #bdcfc4;border-radius:5px;background:#fff}
.layout{display:grid;grid-template-columns:minmax(280px,0.85fr) minmax(300px,1.3fr);gap:16px;align-items:start}
section{background:#fff;padding:clamp(14px,2vw,24px);border:1px solid #d3ddd5;border-radius:10px;min-width:0}
.legend{font-size:12px;color:#51695e;margin:7px 0}.legend i{display:inline-block;width:20px;border-top:2px solid #48685e;margin:0 5px 3px 0}
.legend .back{border-color:#a34c21}.legend .open{border-top:1px dashed #82988f}
#map{background:#f7f9f6;overflow:auto;max-height:68vh;border-radius:6px;text-align:center;padding:8px}
#map svg{vertical-align:middle}g.node a{cursor:pointer}g.node.selected path,g.node.selected polygon{stroke:#11694e;stroke-width:3;fill:#e2f2e7}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:12px}
figure{position:relative;margin:0}figure img{width:100%;aspect-ratio:4/3;object-fit:contain;display:block;background:#eff3ef;border-radius:4px}
figcaption{position:absolute;bottom:5px;left:5px;background:#17382edf;color:white;padding:0 6px;border-radius:3px;font-size:12px;pointer-events:none}
ul{padding-left:20px;margin:3px 0}select{font:inherit;color:inherit}.observation{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px}
@media(max-width:760px){.layout{grid-template-columns:1fr}#map{max-height:48vh}}
</style>
<main><header><h1 id="question"></h1><p class="summary" id="answer"></p><p id="reason"></p>
<div class="controls"><strong id="steps"></strong><a id="end"></a><a id="source" hidden></a></div></header>
<div class="layout"><section><h2>语义拓扑图</h2><div class="legend"><span><i></i>探索</span>
<span><i class="back"></i>回程移动</span><span><i class="open"></i>未进入的入口</span></div><div id="map">__SVG__</div></section>
<section><div class="observation"><h2 id="place"></h2><label>观测步号 <select id="capture"></select></label></div>
<div class="grid" id="images"></div><h3>路标</h3><p id="landmark"></p><h3>观测证据</h3><p id="evidence"></p>
<div id="frontiers"><h3>该次观测记录的入口</h3><ul id="entrances"></ul></div></section></div></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const {graph,result} = JSON.parse(document.getElementById('data').textContent);
const el = id => document.getElementById(id);
const views = {front:'前',right:'右',back:'后',left:'左'};
const answered = result.status === 'answer';
el('question').textContent = result.question;
el('answer').textContent = answered ? '回答 · ' + result.answer : '本题未能作答';
el('reason').textContent = result.evidence;
el('steps').textContent = result.step_unit === 'movement_runs'
  ? '合并步数 ' + result.steps_used + ' / ' + result.step_budget + ' · 底层动作 ' + result.primitive_steps
  : '实际动作 ' + result.primitive_steps + ' / ' + result.step_budget;
function jump(id,label,step) {
  el(id).textContent = label + ' · 观测 ' + step;
  el(id).href = '#step-' + step;
  el(id).hidden = false;
}
jump('end','结束位置',result.primitive_steps);
if (answered) jump('source','答案证据',result.source_step);
const pictures = Object.entries(views).map(([direction,label]) => {
  const figure = document.createElement('figure'), link = document.createElement('a');
  const img = document.createElement('img'), caption = document.createElement('figcaption');
  caption.textContent = label; img.alt = label + '视图原图'; link.target = '_blank'; link.rel = 'noopener';
  link.append(img); figure.append(link,caption); el('images').append(figure);
  return {direction,img,link};
});
function selectCapture() {
  const initial = answered ? result.source_step : result.primitive_steps;
  const step = location.hash ? Number(location.hash.slice(6)) : initial;
  const [id,observations] = Object.entries(graph.nodes).find(([,rows]) => rows.some(o => o.step === step));
  const obs = observations.find(o => o.step === step);
  document.querySelector('#map .selected')?.classList.remove('selected');
  el('place-' + id).classList.add('selected');
  el('place').textContent = '观察节点 · ' + id;
  el('capture').replaceChildren(...observations.map(o => new Option('第 ' + o.step + ' 步',o.step)));
  el('capture').value = step;
  el('landmark').textContent = obs.landmark || '未记录';
  el('evidence').textContent = obs.evidence || '该次观测未记录答题线索';
  const frontiers = Object.values(graph.frontiers).filter(f => f.step === step);
  el('frontiers').hidden = !frontiers.length;
  el('entrances').replaceChildren(...frontiers.map(f => {
    const li = document.createElement('li');
    li.textContent = views[f.view] + ' · ' + f.clue + '（' + (f.state === 'open' ? '未进入' : '已进入') + '）';
    return li;
  }));
  for (const {direction,img,link} of pictures) {
    link.href = obs.rgb + '/' + direction + '.png'; img.src = link.href;
  }
}
el('capture').onchange = () => { location.hash = 'step-' + el('capture').value; };
window.addEventListener('hashchange',selectCapture);
selectCapture();
</script></html>
"""


def export_map(directory):
    directory = Path(directory)
    graph, rounds, result = (json.loads((directory / f"{name}.json").read_text())
                             for name in ("graph", "rounds", "result"))
    data = json.dumps({"graph": graph, "result": result}, ensure_ascii=False).replace("<", r"\u003c")
    before, after = PAGE.split("__SVG__")
    path = directory / "map.html"
    path.write_text(before + topology(graph, rounds, result) + after.replace("__DATA__", data), encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Completed graph-mode run directory")
    print(export_map(parser.parse_args().directory))
