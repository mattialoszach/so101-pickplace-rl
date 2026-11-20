from contextlib import contextmanager
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .env import PickPlaceEnv


def ffmpeg_executable() -> str:
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
    except ImportError as error:
        raise RuntimeError("MP4 recording requires the video extra. Run uv with --extra video.") from error
    return get_ffmpeg_exe()


@contextmanager
def record_frames(env: "PickPlaceEnv", path: Path):
    """Stream RGB frames and publish the MP4 after FFmpeg finishes successfully."""
    executable = ffmpeg_executable()
    if env.render_mode != "rgb_array":
        raise ValueError("Recording requires an evaluation environment with render_mode='rgb_array'")
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = env.video_size
    with TemporaryDirectory(dir=path.parent) as tmp:
        output = Path(tmp) / "episode.mp4"
        command = [
            executable, "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{width}x{height}", "-framerate", str(env.metadata["render_fps"]),
            "-i", "pipe:0", "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(output),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder, encoder.stdin as pipe:
            def capture() -> bool:
                pipe.write(env.render().tobytes())
                return True

            yield capture
        if encoder.returncode != 0:
            raise RuntimeError(f"FFmpeg failed to encode {path} (exit {encoder.returncode})")
        output.replace(path)
