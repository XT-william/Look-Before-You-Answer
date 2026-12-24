"""Run one HGR episode per process, serially, with resource and outcome accounting."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

ROOT = Path(__file__).resolve().parents[1]


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def resource_snapshot(process=None):
    row = dict(utc=datetime.now(timezone.utc).isoformat(),
               disk_free_gib=shutil.disk_usage(ROOT).free/2**30,
               ram_available_gib=psutil.virtual_memory().available/2**30)
    if process is not None:
        try:
            row["episode_rss_gib"] = psutil.Process(process.pid).memory_info().rss/2**30
        except psutil.NoSuchProcess:
            row["episode_rss_gib"] = 0
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True)
    if gpu.returncode == 0:
        memory, utilization = gpu.stdout.strip().splitlines()[0].split(",")
        row.update(gpu_used_mib=int(memory), gpu_utilization_percent=int(utilization))
    else:
        row["gpu_query_failed"] = True
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-index", type=int, default=1)
    parser.add_argument("--end-index", type=int, default=60)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    (out / "tmp").mkdir(exist_ok=True)
    env = os.environ.copy()
    env["TMPDIR"] = str(out / "tmp")
    questions = json.loads((ROOT / "configs/questions60-matched.json").read_text())
    assert 1 <= args.start_index <= args.end_index <= len(questions)
    episodes = []
    previous = {e["question_id"]: e for e in json.loads((out / "episodes.json").read_text())} if (out / "episodes.json").exists() else {}
    # Preserve an already verified prefix (e.g. the first end-to-end smoke episode).
    for question in questions[:args.start_index-1]:
        index, qid = question["sample_index"], question["question_id"]
        directory = out / f"{index:02d}-{qid}"
        result_file = directory / "result.json"
        if qid in previous and previous[qid]["status"] in ("answer", "unanswerable", "method_failed"):
            record = previous[qid]
            assert record["index"] == index
            assert result_file.exists() or (directory / "failure.json").exists()
            episodes.append(record)
            continue
        if result_file.exists():
            result = json.loads(result_file.read_text())
            assert result["question_id"] == qid and result["steps_used"] <= 20
            episodes.append(dict(index=index, question_id=qid, status=result["status"],
                                 answer=result["answer"], steps_used=result["steps_used"],
                                 primitive_steps=result["primitive_steps"],
                                 path_length_m=result["path_length_m"],
                                 elapsed_seconds=result["elapsed_seconds"],
                                 source="completed_before_batch_resource_sampling"))
    save(out / "run-status.json", dict(status="running", pid=os.getpid(),
                                      start_index=args.start_index, end_index=args.end_index,
                                      isolation="one episode per process", episodes=episodes))
    for question in questions[args.start_index-1:args.end_index]:
        index, qid = question["sample_index"], question["question_id"]
        directory = out / f"{index:02d}-{qid}"
        if directory.exists():
            raise FileExistsError(f"Will not overwrite existing episode: {directory}")
        before = resource_snapshot()
        if before["disk_free_gib"] < 3 or before["ram_available_gib"] < 4 or before.get("gpu_query_failed"):
            save(out / "run-status.json", dict(status="stopped_before_episode_resource_limit",
                                              next_index=index, resource=before, episodes=episodes))
            raise SystemExit(2)
        print(f"[{index}/60] {question['question']}", flush=True)
        started = time.monotonic()
        samples = []
        with (logs / f"{index:02d}.log").open("w") as log:
            process = subprocess.Popen([sys.executable, "-u", str(ROOT / "scripts/run_matched.py"),
                                        "--start-index", str(index), "--end-index", str(index),
                                        "--output", str(out)], env=env, stdout=log, stderr=subprocess.STDOUT)
            save(out / "run-status.json", dict(status="running", pid=os.getpid(), episode_pid=process.pid,
                                              current_index=index, current_question_id=qid, episodes=episodes))
            while True:
                sample = resource_snapshot(process)
                sample["question_index"] = index
                samples.append(sample)
                with (out / "resources.jsonl").open("a") as f:
                    f.write(json.dumps(sample) + "\n")
                try:
                    returncode = process.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    pass
        record = dict(index=index, question_id=qid, exit_code=returncode,
                      elapsed_seconds=time.monotonic()-started,
                      peak_sampled_rss_gib=max(s.get("episode_rss_gib", 0) for s in samples),
                      peak_sampled_gpu_mib=max(s.get("gpu_used_mib", 0) for s in samples),
                      min_disk_free_gib=min(s["disk_free_gib"] for s in samples))
        result_file, failure_file = directory / "result.json", directory / "failure.json"
        stop = False
        if returncode == 0 and result_file.exists():
            result = json.loads(result_file.read_text())
            assert result["steps_used"] <= 20
            record.update(status=result["status"], answer=result["answer"],
                          steps_used=result["steps_used"], primitive_steps=result["primitive_steps"],
                          path_length_m=result["path_length_m"])
        elif failure_file.exists():
            failure = json.loads(failure_file.read_text())
            api_errors = list((directory / "api").glob("*.error.json"))
            method_failure = failure["error_type"] == "MotionFailure" or failure["error"].startswith("HGR ")
            stop = bool(api_errors) or not method_failure
            record.update(status="infrastructure_error" if stop else "method_failed",
                          failure=failure, answer="")
        else:
            record.update(status="process_error", answer="")
            stop = True
        episodes.append(record)
        save(out / "episodes.json", episodes)
        print(f"[{index}/60] {record['status']}; elapsed={record['elapsed_seconds']:.1f}s; "
              f"peak sampled GPU={record['peak_sampled_gpu_mib']} MiB", flush=True)
        if stop:
            save(out / "run-status.json", dict(status="stopped_on_infrastructure_error",
                                              failed_index=index, episodes=episodes))
            raise SystemExit(1)
    save(out / "run-status.json", dict(status="completed", start_index=args.start_index,
                                      end_index=args.end_index, episodes=episodes))


if __name__ == "__main__":
    main()
