"""Run a simulation episode with optional native viewing or MP4 recording."""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


@contextmanager
def _video_writer(path: Path | None, fps: int):
    if path is None:
        yield None
        return

    from imageio.v2 import get_writer

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}.", suffix=".mp4", delete=False) as file:
        temporary_path = Path(file.name)
    try:
        with get_writer(
            temporary_path,
            format="FFMPEG",
            mode="I",
            fps=fps,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=2,
            ffmpeg_log_level="error",
        ) as writer:
            yield writer
        if temporary_path.stat().st_size == 0:
            raise RuntimeError("FFmpeg returned an empty MP4 file")
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _rgb_frame(rendered) -> np.ndarray:
    if hasattr(rendered, "detach"):
        rendered = rendered.detach().cpu().numpy()
    frame = np.asarray(rendered)
    if frame.ndim == 4 and frame.shape[0] == 1:
        frame = frame[0]
    if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
        raise RuntimeError("ManiSkill must return a single uint8 RGB image for MP4 recording")
    return np.ascontiguousarray(frame)


def run_demo(
    *,
    policy: str,
    scenario: str,
    severity: float,
    seed: int,
    horizon: int,
    checkpoint: Path | None = None,
    mode: str = "none",
    video: Path | None = None,
    render_backend: str = "cpu",
    manual: bool = False,
) -> dict:
    """Run one episode. In the native viewer, I requests a fault and Q exits."""
    if mode not in {"none", "human", "rgb_array"}:
        raise ValueError(f"unsupported demo render mode: {mode}")
    if manual and mode != "human":
        raise ValueError("manual intervention requires the native viewer")
    if video is not None:
        video = Path(video)
        if video.suffix.lower() != ".mp4":
            raise ValueError("video filename must end in .mp4")
        if mode == "human":
            raise ValueError("choose native viewing or MP4 recording for a demo run")
        mode = "rgb_array"

    learned = policy in {"ppo", "residual", "residual-always"}
    if learned and checkpoint is None:
        raise ValueError(f"{policy} requires a trained checkpoint")
    if not learned and checkpoint is not None:
        raise ValueError(f"{policy} does not use a checkpoint")

    from roboadapt.experiment import Episode

    episode = Episode(
        policy=policy,
        scenario=scenario,
        severity=severity,
        horizon=horizon,
        render=mode,
        render_backend=render_backend,
        manual=manual,
    )
    try:
        observation = episode.reset(seed)
        predict = None
        if checkpoint is not None:
            from roboadapt.ppo import load_policy

            checkpoint_policy = "residual" if policy == "residual-always" else policy
            predict = load_policy(checkpoint, policy=checkpoint_policy, observation_size=episode.observation_size)

        terminated = truncated = viewer_closed = False
        with _video_writer(video, episode.control_hz) as writer:
            if writer is not None:
                writer.append_data(_rgb_frame(episode.render()))
            while not (terminated or truncated):
                tick = time.monotonic()
                if mode == "human":
                    viewer = episode.render()
                    if viewer.closed or viewer.window.should_close or viewer.window.key_press("q"):
                        viewer_closed = True
                        break
                    if manual and viewer.window.key_press("i"):
                        episode.request_intervention()

                action = predict(observation) if predict is not None else None
                observation, _, terminated, truncated, _ = episode.step(action)
                if writer is not None:
                    writer.append_data(_rgb_frame(episode.render()))
                if mode == "human":
                    time.sleep(max(0.0, 1 / episode.control_hz - (time.monotonic() - tick)))

            result = episode.result()
            if viewer_closed:
                result["viewer_closed"] = True
        if video is not None:
            result["video"] = str(video)
        return result
    finally:
        episode.close()
