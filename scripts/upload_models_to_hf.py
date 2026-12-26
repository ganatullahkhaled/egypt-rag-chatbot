"""Upload the chatbot model folders to Hugging Face.

Run this where the model folders already are (e.g. Google Colab with
Drive mounted), so multi-GB weights never pass through a laptop upload.

Setup:
    pip install huggingface_hub
    # Create a WRITE token at https://huggingface.co/settings/tokens
    # and expose it as an environment variable / Colab secret:
    export HF_TOKEN=hf_...        # never hardcode or commit the token

Usage:
    python scripts/upload_models_to_hf.py \
        --merged-model "/path/to/llm/merged-model" \
        --lora-adapter "/path/to/llm/lora-adapter" \
        --whisper-adapter "/path/to/whisper_model_finalll"

Any subset of the three folders can be uploaded in one run. Repositories
are created public if they do not exist yet; uploading again updates them.
Model cards in docs/model-cards/ are uploaded as each repo's README.md.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HF_USER = "GanatullahKhaled"
REPOS = {
    "merged_model": f"{HF_USER}/egypt-rag-arabic-llm",
    "lora_adapter": f"{HF_USER}/egypt-rag-arabic-llm-lora",
    "whisper_adapter": f"{HF_USER}/egypt-whisper-arabic-lora",
}
CARDS = {
    "merged_model": "docs/model-cards/egypt-rag-arabic-llm.md",
    "lora_adapter": "docs/model-cards/egypt-rag-arabic-llm-lora.md",
    "whisper_adapter": "docs/model-cards/egypt-whisper-arabic-lora.md",
}
# Never upload training checkpoints / optimizer state / local junk.
IGNORE = [
    "checkpoint-*",
    "optimizer.pt",
    "scheduler.pt",
    "trainer_state.json",
    "training_args.bin",
    ".ipynb_checkpoints/*",
    "__pycache__/*",
    "*.pyc",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merged-model", help="Folder with the merged LLM")
    parser.add_argument("--lora-adapter", help="Folder with the LLM LoRA adapter")
    parser.add_argument("--whisper-adapter", help="Folder with the Whisper adapter")
    parser.add_argument(
        "--private", action="store_true", help="Create repos as private"
    )
    args = parser.parse_args(argv)

    selected = {
        key: getattr(args, key)
        for key in REPOS
        if getattr(args, key)
    }
    if not selected:
        parser.error("pass at least one of --merged-model/--lora-adapter/--whisper-adapter")

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
    if not token:
        print(
            "HF_TOKEN is not set. Create a write token at "
            "https://huggingface.co/settings/tokens and export it first.",
            file=sys.stderr,
        )
        return 2

    for key, folder in selected.items():
        path = Path(folder)
        if not path.is_dir():
            print(f"Folder not found: {path}", file=sys.stderr)
            return 2
        if not any(path.iterdir()):
            print(f"Folder is empty: {path}", file=sys.stderr)
            return 2

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    who = api.whoami()
    print(f"Authenticated as: {who.get('name')}")

    for key, folder in selected.items():
        repo_id = REPOS[key]
        print(f"\n=== {key}: {folder} -> https://huggingface.co/{repo_id}")
        api.create_repo(
            repo_id=repo_id,
            repo_type="model",
            private=args.private,
            exist_ok=True,
        )
        api.upload_folder(
            folder_path=folder,
            repo_id=repo_id,
            repo_type="model",
            ignore_patterns=IGNORE,
            commit_message=f"Upload {key.replace('_', ' ')} for Egypt RAG Chatbot",
        )
        card = Path(CARDS[key])
        if card.is_file():
            api.upload_file(
                path_or_fileobj=str(card),
                path_in_repo="README.md",
                repo_id=repo_id,
                repo_type="model",
                commit_message="Add model card",
            )
        print(f"Done: https://huggingface.co/{repo_id}")

    print(
        "\nNext: update the Model downloads table in the GitHub README "
        "with the links above."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
