"""Responses API transport for unchanged HGR text/image prompts."""
import hashlib
import os
import json
from pathlib import Path
import time

import httpx


class ResponsesAPI:
    def __init__(self, config_path):
        cfg = json.loads(Path(config_path).read_text())
        key = cfg.get("api_key", "").strip() or os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise ValueError("Set OPENAI_API_KEY before starting the benchmark")
        self.public_config = {k: cfg[k] for k in ("base_url", "model", "reasoning_effort")}
        self.client = httpx.Client(base_url=cfg["base_url"].rstrip("/") + "/",
                                  headers={"Authorization": "Bearer " + key}, timeout=240)
        self.directory = None
        self.counter = 0
        self.failure = None
        self._allow_empty_text = False

    def begin_episode(self, directory):
        self.directory = directory / "api"
        self.directory.mkdir()
        self.counter = 0
        self.failure = None

    def call(self, system_prompt, contents):
        self.check()
        content, audit = [], []
        for item in contents:
            content.append({"type": "input_text", "text": item[0]})
            entry = {"text": item[0]}
            if len(item) == 2:
                content.append({"type": "input_image", "image_url": "data:image/png;base64," + item[1], "detail": "high"})
                entry["image_base64_sha256"] = hashlib.sha256(item[1].encode()).hexdigest()
            audit.append(entry)
        body = dict(model=self.public_config["model"],
                    reasoning={"effort": self.public_config["reasoning_effort"]},
                    instructions=system_prompt,
                    input=[{"role": "user", "content": content}], store=False)
        self.counter += 1
        prefix = self.directory / f"{self.counter:04d}"
        prefix.with_suffix(".request.json").write_text(json.dumps({
            **self.public_config, "system_prompt": system_prompt, "contents": audit,
            "empty_text_allowed_for_prefilter": self._allow_empty_text}, indent=2))
        started = time.monotonic()
        try:
            response = self.client.post("responses", json=body)
            if response.status_code != 200:
                # Do not log headers, credentials or arbitrary error bodies.
                raise RuntimeError(f"Responses API returned HTTP {response.status_code}")
            result = response.json()
            prefix.with_suffix(".response.json").write_text(json.dumps(result, indent=2))
            if result.get("status") != "completed":
                raise RuntimeError(f"Responses API status: {result.get('status')}")
            text_parts = [part["text"] for output in result.get("output", [])
                             if output.get("type") == "message"
                             for part in output.get("content", []) if part.get("type") == "output_text"]
            text = "\n".join(text_parts)
            if not text_parts or (not text.strip() and not self._allow_empty_text):
                raise RuntimeError("Responses API returned no answer text")
            return text
        except Exception as exc:
            self.failure = f"{type(exc).__name__}: API call {self.counter} failed; see API status log"
            prefix.with_suffix(".error.json").write_text(json.dumps({
                "type": type(exc).__name__,
                "http_status": response.status_code if 'response' in locals() else None,
                "elapsed_seconds": time.monotonic() - started}))
            raise RuntimeError(self.failure) from None

    def check(self):
        if self.failure:
            raise RuntimeError(self.failure)

    def install(self):
        # All three modules import the same upstream call function by name.
        # Check the sticky error after each stage: an upstream heuristic fallback
        # after a failed request must never become a completed benchmark result.
        import src.eval_utils_gpt_aeqa as evaluation
        import src.hypothesis_node_predictor as predictor
        import src.semantic_critic as critic
        original_prefilter = evaluation.get_prefiltering_classes
        def prefilter_with_empty_selection(*args, **kwargs):
            self._allow_empty_text = True
            try:
                return original_prefilter(*args, **kwargs)
            finally:
                self._allow_empty_text = False
        evaluation.get_prefiltering_classes = prefilter_with_empty_selection
        evaluation.call_openai_api = self.call
        predictor.call_openai_api = self.call
        critic.call_openai_api = self.call
