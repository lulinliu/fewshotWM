#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download


PROPOSE_DIR = Path(__file__).resolve().parent


REQUIRED_FILES = [
    'config.json',
    'model.safetensors',
    'processor_config.json',
    'sam3.pt',
    'tokenizer.json',
    'tokenizer_config.json',
    'merges.txt',
    'vocab.json',
    'special_tokens_map.json',
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Populate propose/sam_cache for SAM3.')
    p.add_argument(
        '--cache-dir',
        type=Path,
        default=Path('/DATA2/lulin2/oneshotWM/lingbot-va/propose/sam_cache'),
    )
    p.add_argument(
        '--local-source',
        type=Path,
        default=Path('/DATA2/lulin2/sam3/hf_cache'),
        help='Existing local SAM3 Hugging Face cache to reuse first.',
    )
    p.add_argument('--repo-id', default='facebook/sam3')
    p.add_argument('--mode', choices=['symlink', 'copy'], default='symlink')
    p.add_argument('--download-if-missing', action='store_true')
    p.add_argument('--hf-token-env', default='HF_TOKEN')
    return p.parse_args()



def validate_cache(cache_dir: Path) -> list[str]:
    missing = []
    for name in REQUIRED_FILES:
        if not (cache_dir / name).exists():
            missing.append(name)
    return missing



def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    if dst.exists() or dst.is_symlink():
        return
    if mode == 'symlink':
        dst.symlink_to(src)
        return
    if src.is_dir():
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)



def populate_from_local(local_source: Path, cache_dir: Path, mode: str) -> None:
    if not local_source.is_dir():
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    for item in local_source.iterdir():
        link_or_copy(item, cache_dir / item.name, mode)



def download_from_hf(cache_dir: Path, repo_id: str, token_env: str) -> None:
    token = os.environ.get(token_env)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(cache_dir),
        token=token,
    )



def main() -> None:
    args = parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    populate_from_local(args.local_source, args.cache_dir, args.mode)
    missing = validate_cache(args.cache_dir)
    if not missing:
        print(f'[OK] SAM3 cache ready at {args.cache_dir}')
        return

    print(f'[WARN] Missing files after local sync: {missing}')
    if not args.download_if_missing:
        raise SystemExit(
            'Local cache is incomplete. Re-run with --download-if-missing after authenticating to Hugging Face for the gated facebook/sam3 repo.'
        )

    print('[INFO] Attempting gated download from Hugging Face...')
    download_from_hf(args.cache_dir, args.repo_id, args.hf_token_env)
    missing = validate_cache(args.cache_dir)
    if missing:
        raise SystemExit(f'Download finished but cache is still incomplete: {missing}')
    print(f'[OK] Downloaded SAM3 cache to {args.cache_dir}')


if __name__ == '__main__':
    main()
