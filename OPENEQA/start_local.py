"""Start the existing learned policy and Habitat bridge; Ctrl+C stops both."""
import json
import subprocess
import sys

from runtime import HERE, ROOT, local_environment


def main():
    config = json.loads((HERE / "config.json").read_text())
    env = local_environment(config)
    with subprocess.Popen([
        sys.executable, "-m", "supernav.methods.localnav.server",
        "--backend", "nomad", "--checkpoint", str(ROOT / "checkpoints/learned-executor/ckpt_latest125.pt"),
        "--host", "127.0.0.1", "--port", str(config["policy_port"]), "--device", "cuda",
    ], env=env) as policy, subprocess.Popen([
        sys.executable, "-m", "supernav", "habitat-bridge",
        "--host", "127.0.0.1", "--port", str(config["bridge_port"]), "--session-idle-timeout-s", "0",
    ], env=env) as bridge:
        try:
            bridge.wait()
        finally:
            bridge.terminate()
            policy.terminate()


if __name__ == "__main__":
    main()
