"""Prepare an isolated upstream DeepSeek config and tokenizer for GGUF experiments."""

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


REPOSITORY = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")


def prepare(output: Path) -> str:
    revision = HfApi().model_info(REPOSITORY).sha
    if not revision:
        raise RuntimeError("The upstream repository did not provide a revision")
    output.mkdir(parents=True, exist_ok=False)
    for name in FILES:
        hf_hub_download(REPOSITORY, name, revision=revision, local_dir=output)
    config_path = output / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("model_type") != "deepseek_v41":
        raise ValueError("The upstream configuration is not DeepSeek V4.1")
    # GGUF weight quantization is handled by the paged loader, not HF FP8.
    config.pop("quantization_config", None)
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return revision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory outside the model folders")
    args = parser.parse_args()
    print(f"Prepared {args.output} from upstream revision {prepare(args.output)}")
