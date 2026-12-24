"""Run one OpenEQA experiment group on the fixed 60-question sample."""
import argparse
from datetime import datetime
from getpass import getpass
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
GROUP_ARGS = {
    1: ["--max-steps", "0"],
    2: ["--config", str(HERE / "config-random.json")],
    3: [],
    4: ["--graph"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", type=int, choices=GROUP_ARGS)
    group = parser.parse_args().group
    sample = json.loads((HERE / "questions60.json").read_text())
    group_dir = HERE.parent / "result" / str(group)
    completed = set()
    for path in group_dir.glob("*/*/result.json"):
        try:
            result = json.loads(path.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if group == 4 and not path.with_name("map.html").is_file():
            continue
        if result.get("status") in ("answer", "unanswerable"):
            completed.add(result["question_id"])

    batch = group_dir / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    env = os.environ.copy()

    with TemporaryDirectory() as tmp:
        start = Path(tmp) / "start.json"
        for index, row in enumerate(sample["questions"], 1):
            question_id = row["question_id"]
            if question_id in completed:
                print(f"[{index}/{len(sample['questions'])}] 已完成，跳过：{row['question']}", flush=True)
                continue
            if not env.get("OPENAI_API_KEY"):
                env["OPENAI_API_KEY"] = getpass("OPENAI_API_KEY: ").strip()
            scene = row["episode_history"].rsplit("-", 1)[1]
            start.write_text(json.dumps(sample["scene_starts"][scene]))
            output = batch / f"{index:02d}-{question_id}"
            print(f"[{index}/{len(sample['questions'])}] {row['question']}", flush=True)
            subprocess.run(
                [sys.executable, "-u", str(HERE / "run.py"), "--question-id", question_id,
                 "--start", str(start), "--output", str(output), *GROUP_ARGS[group]],
                cwd=HERE.parent, env=env, check=True,
            )


if __name__ == "__main__":
    main()
