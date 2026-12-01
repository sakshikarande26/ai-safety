"""Start a local llama-server for the critic model, with the settings in config.yaml.

    python -m critic.serve --model qwen3.5-4b        # leave it running; Ctrl+C stops it

Looks for llama-server in $LLAMA_SERVER (else on PATH) and the model file in $MODELS_DIR
(else ~/models). On COOK use critic/critic.sbatch instead.
"""

import argparse
import os
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlparse

from harness import llm


def server_command(cfg, model: str, binary: str, models_dir: Path):
    m = cfg["models"][model]
    s = next((s for s in cfg["servers"].values() if s["alias"] == m["model_id"]), None)
    if s is None:
        raise SystemExit(f"no servers block in config.yaml with alias {m['model_id']!r}")
    provider = m["provider"]
    # Same URL the client uses: <PROVIDER>_BASE_URL if set, else the base_url in config.yaml.
    url = os.environ.get(f"{provider.upper()}_BASE_URL", cfg["providers"][provider]["base_url"])
    port = urlparse(url).port
    args = [binary, "-m", models_dir / s["gguf"], "--alias", s["alias"], "-c", s["ctx"],
            "-ub", s["ubatch"], "-fa", s["flash_attn"], "-ctk", s["cache_type_k"],
            "-np", 1, "--jinja", *s["extra"], "--host", "127.0.0.1", "--port", port]
    return [str(a) for a in args]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None, help="key under models in config.yaml (default: roles.critic)")
    args = p.parse_args()
    cfg = llm.load_config()  # honors HARNESS_CONFIG
    binary = os.environ.get("LLAMA_SERVER") or shutil.which("llama-server")
    if not binary or not Path(binary).exists():
        raise SystemExit("llama-server not found: set LLAMA_SERVER to its full path")
    models_dir = Path(os.environ.get("MODELS_DIR") or Path.home() / "models")
    command = server_command(cfg, args.model or cfg["roles"]["critic"]["model"], binary, models_dir)
    if not Path(command[2]).exists():
        raise SystemExit(f"model file not found: {command[2]}")
    print(" ".join(command), flush=True)
    try:
        raise SystemExit(subprocess.call(command))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
