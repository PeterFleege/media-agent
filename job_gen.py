"""Keyframe images and the keyframe video as a Nebius Job.

Runs on the Module 1 worker image (docker.io/mnrozhkov/santa-worker:v0.1.0).

Requests:

    {"kind": "images", "prompts": [...], "width": 832, "height": 480, "out": "/data/jobs/<name>"}
    {"kind": "video", "prompt": "...", "image": "/job/keyframe.png", "width": 832, "height": 480,
     "out": "/data/jobs/<name>"}

The Job writes image-<i>.png or video.mp4 to `out`, plus metrics.json (`load_s`, `latency_s`).
"""

import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, "/app")  # the worker's own code: common.py, models.py


def now() -> str:
    # timezone.utc, not datetime.UTC: runs on the worker image's Python, whatever its version
    return datetime.now(timezone.utc).isoformat()  # noqa: UP017


def log(message: str) -> None:
    print(f"{now()} {message}", flush=True)  # shows up in `nebius ai job logs`


def make_images(
    prompts: list[str], out: Path, width: int, height: int
) -> tuple[float, list[float]]:
    """Load Sana once, then make one image per prompt. Returns the load time and each image's time."""
    import torch

    from common import load_pipeline
    from models import SANA

    spec = SANA.with_overrides(width=width, height=height)  # Sana needs multiples of 32

    start = time.monotonic()
    pipe = load_pipeline(spec)
    load_s = time.monotonic() - start
    log(f"image model loaded in {load_s:.1f} s")

    gen_s = []
    for i, prompt in enumerate(prompts):
        start = time.monotonic()
        # a different seed per image, so two similar prompts still give two different options
        generator = torch.Generator(device="cuda").manual_seed(spec.seed + i)
        image = pipe(prompt=prompt, **spec.params, generator=generator).images[0]
        gen_s.append(time.monotonic() - start)
        image.save(out / f"image-{i}.png")  # a PNG can be written to the bucket mount directly
        log(f"image-{i}.png in {gen_s[-1]:.1f} s")
    return load_s, gen_s


def make_video(
    prompt: str, image_path: Path, out: Path, width: int, height: int
) -> tuple[float, list[float]]:
    """Load Wan2.2 image-to-video and animate the keyframe. Returns load and generation time."""
    import torch
    from diffusers import WanImageToVideoPipeline
    from diffusers.utils import export_to_video
    from PIL import Image, ImageOps

    from models import WAN_I2V

    spec = WAN_I2V.with_overrides(width=width, height=height)

    with Image.open(image_path) as still:  # open first: a missing file fails before the download
        first_frame = ImageOps.fit(still.convert("RGB"), spec.size)

    start = time.monotonic()
    pipe = WanImageToVideoPipeline.from_pretrained(spec.model, torch_dtype=torch.bfloat16).to("cuda")
    load_s = time.monotonic() - start
    log(f"video model loaded in {load_s:.1f} s")

    start = time.monotonic()
    generator = torch.Generator(device="cuda").manual_seed(spec.seed)
    frames = pipe(image=first_frame, prompt=prompt, **spec.params, generator=generator).frames[0]
    tmp = Path("/tmp/video.mp4")  # an MP4 can't be written straight to the bucket mount
    export_to_video(frames, str(tmp), fps=spec.fps)
    shutil.copyfile(tmp, out / "video.mp4")
    gen_s = [time.monotonic() - start]
    log(f"video.mp4 in {gen_s[0]:.1f} s")
    return load_s, gen_s


def main(request_path: str) -> None:
    request = json.loads(Path(request_path).read_text())
    kind = request["kind"]
    if kind not in ("images", "video"):
        raise ValueError(f"unknown kind: {kind}")
    out = Path(request["out"])
    out.mkdir(parents=True, exist_ok=True)

    started_at = now()
    width, height = request["width"], request["height"]
    if kind == "images":
        log(f"images: {str(request['prompts'])[:80]}")
        load_s, gen_s = make_images(request["prompts"], out, width, height)
    else:
        log(f"video: {request['prompt'][:80]}")
        image = Path(request["image"])
        load_s, gen_s = make_video(request["prompt"], image, out, width, height)
    log(f"generated in {sum(gen_s):.1f} s")

    metrics = {
        "kind": request["kind"],
        "started_at": started_at,
        "finished_at": now(),
        "load_s": round(load_s, 1),
        "latency_s": [round(s, 1) for s in gen_s],
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log(f"finished: {out}")


if __name__ == "__main__":
    main(sys.argv[1])
