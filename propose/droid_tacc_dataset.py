from __future__ import annotations

from dataclasses import dataclass
import json
import re
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class DroidTaccEpisode:
    episode_id: str
    split: str
    annotation_path: Path
    instruction: str
    exterior1_path: Path
    exterior2_path: Path
    wrist_path: Path | None


def normalize_episode_id(value: str) -> str:
    stem = Path(str(value)).stem
    match = re.search(r"(\d+)$", stem)
    if not match:
        raise ValueError(f"Could not extract episode id from: {value}")
    return str(int(match.group(1)))


def find_annotation_path(data_root: Path, episode_id: str) -> Path:
    for split in ("train", "val"):
        candidate = data_root / "annotation" / split / f"{episode_id}.json"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find annotation for episode {episode_id} under {data_root}")


def list_droid_tacc_episodes(data_root: Path) -> list["DroidTaccEpisode"]:
    annotation_paths = []
    for split in ("train", "val"):
        annotation_paths.extend(sorted((data_root / "annotation" / split).glob("*.json")))

    episodes = [load_episode_from_annotation(path, data_root) for path in annotation_paths]
    return sorted(episodes, key=lambda episode: (int(normalize_episode_id(episode.episode_id)), episode.split))


def load_episode_ids_from_files(paths: Iterable[Path]) -> set[str]:
    episode_ids: set[str] = set()
    for path in paths:
        for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            for token in re.split(r"[\s,]+", line):
                if not token:
                    continue
                if "-" in token:
                    start_str, end_str = token.split("-", 1)
                    start_id = int(normalize_episode_id(start_str))
                    end_id = int(normalize_episode_id(end_str))
                    if end_id < start_id:
                        raise ValueError(f"Invalid decreasing episode range: {token}")
                    episode_ids.update(str(episode_id) for episode_id in range(start_id, end_id + 1))
                    continue
                episode_ids.add(normalize_episode_id(token))
    return episode_ids


def filter_episodes_by_exclusion_files(
    episodes: list["DroidTaccEpisode"],
    exclusion_files: Iterable[Path],
) -> list["DroidTaccEpisode"]:
    excluded_episode_ids = load_episode_ids_from_files(exclusion_files)
    if not excluded_episode_ids:
        return list(episodes)
    return [
        episode
        for episode in episodes
        if normalize_episode_id(episode.episode_id) not in excluded_episode_ids
    ]


def load_episode_from_annotation(annotation_path: Path, data_root: Path) -> DroidTaccEpisode:
    payload = json.loads(annotation_path.read_text(encoding="utf-8"))
    videos = payload.get("videos") or []
    if len(videos) < 2:
        raise ValueError(f"Expected at least two videos in {annotation_path}, found {len(videos)}")

    split = annotation_path.parent.name
    instruction_list = payload.get("texts") or []
    instruction = (instruction_list[0] if instruction_list else "").strip()

    def resolve_video(index: int) -> Path | None:
        if index >= len(videos):
            return None
        rel_path = (videos[index] or {}).get("video_path", "").strip()
        if not rel_path:
            return None
        return data_root / rel_path

    exterior1_path = resolve_video(0)
    exterior2_path = resolve_video(1)
    wrist_path = resolve_video(2)
    if exterior1_path is None or exterior2_path is None:
        raise ValueError(f"Missing exterior video paths in {annotation_path}")

    return DroidTaccEpisode(
        episode_id=str(payload.get("episode_id", annotation_path.stem)),
        split=split,
        annotation_path=annotation_path,
        instruction=instruction,
        exterior1_path=exterior1_path,
        exterior2_path=exterior2_path,
        wrist_path=wrist_path,
    )


def resolve_episode_from_compare_row(row: dict, data_root: Path) -> DroidTaccEpisode:
    candidates = [row.get("episode"), row.get("episode_file")]
    last_error: Exception | None = None
    for candidate in candidates:
        if not candidate:
            continue
        try:
            episode_id = normalize_episode_id(candidate)
            annotation_path = find_annotation_path(data_root, episode_id)
            return load_episode_from_annotation(annotation_path, data_root)
        except Exception as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    raise ValueError(f"Could not resolve episode from row: {row}")
