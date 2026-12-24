"""Local service settings shared by the EQA runner and service launcher."""
import os
from pathlib import Path

from supernav.runtime.cloud_agent import learned_recipe

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def local_environment(config):
    recipe = learned_recipe()
    env = dict(os.environ)
    env.update(recipe["mcp"]["environment"])
    env.update(recipe["arms"]["default"]["environment"])
    env.update({
        "NAV_BRIDGE_HOST": "127.0.0.1",
        "NAV_BRIDGE_PORT": str(config["bridge_port"]),
        "NAV_LOCALNAV_URL": f"http://127.0.0.1:{config['policy_port']}",
        "NAV_ARTIFACTS_DIR": str(HERE / "artifacts"),
        "SUPERNAV_PRIMITIVE_TRACE_DIR": str(HERE / "artifacts/primitive-traces"),
        "HAB_MCP_GLOBAL_TASK": "1",
        "HAB_MCP_GATE_ENABLED": "0",
        "HAB_MCP_TOOL_WHITELIST": ",".join(recipe["arms"]["default"]["tool_whitelist"]),
        "HAB_MCP_INIT_DEFAULTS_JSON": "{}",
        "HAB_MCP_POINT_CAPTURE_DIR": "",
        "TORCH_HOME": str(ROOT / ".cache/torch"),
        "NO_PROXY": "127.0.0.1,localhost,::1",
        "no_proxy": "127.0.0.1,localhost,::1",
    })
    return env
