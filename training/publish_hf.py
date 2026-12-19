"""Create niniblade/MyLin and upload the staged release (v1.0)."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi, create_repo

REPO_ID = "niniblade/MyLin"
FOLDER = Path(__file__).resolve().parent.parent / "hf_release"


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish MyLin to Hugging Face")
    parser.add_argument("--repo-id", default=REPO_ID)
    parser.add_argument("--folder", type=Path, default=FOLDER)
    args = parser.parse_args()
    if not args.folder.exists():
        raise SystemExit(f"missing release folder: {args.folder} (run prepare_hf.py)")

    create_repo(args.repo_id, repo_type="model", exist_ok=True, private=False)
    api = HfApi()
    api.upload_folder(
        repo_id=args.repo_id,
        folder_path=str(args.folder),
        repo_type="model",
        commit_message="MyLin v1.0: verified SFT+GRPO 4B orchestrator + dataset",
    )
    print(f"published {args.folder} to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
