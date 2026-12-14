import hashlib
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import nebius_serverless as ns
from pydantic import BaseModel, model_validator

from gpu_utils import FINAL

CODE = Path(__file__).resolve().parent  # the folder with job_gen.py: each Job injects it from here

WORKER_IMAGE = "docker.io/mnrozhkov/santa-worker:v0.1.0"  # Sana and Wan2.2
BUCKET = os.environ.get("BUCKET")
assert BUCKET, "Set BUCKET in .env to your bucket from Module 1, and load .env before importing this file"

KEYFRAME_SIZE = (832, 480)  # the video's shape (WAN_I2V's default): nothing gets cropped
USD_PER_HOUR = None         # your H100 spot price: set it here to fill print_costs() at the end
HANDOFF = Path("handoff")   # next to the notebooks: step 1 writes it, you commit it, step 2 reads it


# --- The judge's answer ------------------------------------------------------------------------


class Review(BaseModel):
    verdict: Literal["PASS", "RETRY"]
    problems: list[str]
    fix: str

    @model_validator(mode="after")
    def retry_says_what_to_change(self):
        if self.verdict == "RETRY" and not (self.problems and self.fix.strip()):
            raise ValueError("A RETRY needs at least one problem and a fix for the prompt.")
        return self


# --- GPU Jobs ------------------------------------------------------------------------------------

jobs = []  # every Job this kernel created, so a notebook can cancel and clean them up


def preempted(job) -> bool:
    """Whether the Job ended in ERROR because Nebius took the spot GPU back."""
    details = job.record["status"].get("state_details") or {}
    return job.status == "ERROR" and details.get("code") == "Preempted"


def run_gpu_job(name: str, request: dict, extra_files: tuple[Path, ...] = ()) -> tuple[Path, float]:
    """Run job_gen.py on a GPU with this request. Returns the local folder and the seconds billed."""
    local = Path("out/jobs") / name
    local.mkdir(parents=True, exist_ok=True)
    req = local / "request.json"
    req.write_text(json.dumps({**request, "out": f"/data/jobs/{name}"}))  # the Job writes into the bucket

    inject = [
        f"{CODE / 'job_gen.py'}:/job/job_gen.py",
        f"{req.resolve()}:/job/request.json",
        *[f"{p.resolve()}:/job/{p.name}" for p in extra_files],  # e.g. the keyframe for the video
    ]
    started = time.monotonic()
    for attempt in (1, 2):  # a second Job only if Nebius took the GPU back
        job = ns.Job(
            name=f"{name}-{attempt}",
            image=WORKER_IMAGE,
            command=["python", "/job/job_gen.py", "/job/request.json"],
            gpu="h100",
            pricing="spot",
            timeout="1h",
            disk="500Gi",
            volumes=[f"s3://{BUCKET}:/data"],
            inject_files=inject,
        ).create()
        jobs.append(job)
        job.wait()
        if not preempted(job):
            break
        print(f"Job {job.id} was preempted: creating it once more")
    seconds = time.monotonic() - started  # both Jobs, if there were two: both are billed
    if job.status != "COMPLETED":
        raise RuntimeError(f"Job {job.id} ended {job.status}: see nebius ai job logs {job.id}")
    return local, seconds


def cancel_job(job) -> bool:
    """Cancel the Job if it hasn't ended. Returns whether it was cancelled."""
    job.get(quiet=True)
    if job.status in FINAL:
        return False
    job.cancel()
    return True


# --- Your own image as the keyframe --------------------------------------------------------------


def prepare_keyframe(
    source: Path, target: Path, size: tuple[int, int] = KEYFRAME_SIZE, centering: tuple[float, float] = (0.5, 0.5)
) -> Path:
    """Turn any picture into a PNG of exactly `size`, cropping the edges to fit and never stretching.

    job_gen.py resizes the keyframe to the video's size, which would stretch a picture of another
    shape: so the shape is fixed here, where you can see what is cut off. centering says which part
    to keep: (0.5, 0.5) the middle, (0.5, 0.0) the top, (0.5, 1.0) the bottom.
    """
    from PIL import Image, ImageOps

    image = ImageOps.exif_transpose(Image.open(source))  # a phone photo's rotation lives in its metadata
    if image.mode in ("RGBA", "LA", "P"):  # transparency would turn black: put the picture on white
        image = image.convert("RGBA")
        flat = Image.new("RGB", image.size, "white")
        flat.paste(image, mask=image.getchannel("A"))
        image = flat
    else:
        image = image.convert("RGB")
    fitted = ImageOps.fit(image, size, method=Image.Resampling.LANCZOS, centering=centering)
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    fitted.save(target, format="PNG")
    return Path(target)


# --- The handoff from step 1 to step 2 ---------------------------------------------------------


def sha256_file(path: Path) -> str:
    """A fingerprint of the file's bytes: change one byte and it changes completely."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_handoff(keyframe: Path, review: Review, *, image_prompt: str, brief: str, judge_model: str) -> Path:
    """Step 1's last act: copy the PASS keyframe into handoff/ and record what the judge said about it."""
    if review.verdict != "PASS":
        raise ValueError("Only a keyframe that got PASS can be handed to step 2")
    HANDOFF.mkdir(exist_ok=True)
    target = HANDOFF / "keyframe.png"
    shutil.copy(keyframe, target)
    record = {
        "keyframe": target.name,
        "sha256": sha256_file(target),  # ties the verdict to these exact bytes
        "review": review.model_dump(),
        "image_prompt": image_prompt,
        "brief": brief,
        "judge_model": judge_model,
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    path = HANDOFF / "handoff.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path


def load_handoff() -> dict:
    """Step 2's gate, before any GPU starts: a keyframe that got PASS, byte for byte as reviewed."""
    path = HANDOFF / "handoff.json"
    if not path.is_file():
        raise RuntimeError(f"No {path}: run step 1 (05a-keyframes.ipynb) until an image gets PASS")
    record = json.loads(path.read_text())
    keyframe = HANDOFF / record["keyframe"]
    if not keyframe.is_file():
        raise RuntimeError(f"{keyframe} is missing: restore it (git restore {keyframe}) or redo step 1")
    review = Review.model_validate(record["review"])
    if review.verdict != "PASS":
        raise RuntimeError(f"{path} records {review.verdict}, not PASS: no video from this keyframe")
    if sha256_file(keyframe) != record["sha256"]:
        raise RuntimeError(f"{keyframe} changed after the judge reviewed it: restore it or redo step 1")
    record["keyframe_path"] = keyframe
    return record


# --- git checks (read-only) --------------------------------------------------------------------


def git(*args: str) -> str:
    """Run a git command and return its output. The notebooks only use it to look, never to commit."""
    try:
        result = subprocess.run(["git", *args], capture_output=True, text=True)
    except FileNotFoundError:
        return "fatal: git isn't installed"
    return (result.stdout + result.stderr).strip()


def ignore_status(path: Path) -> str:
    """Whether git ignores this file: .env must never be committed, it holds your keys."""
    try:
        code = subprocess.run(["git", "check-ignore", "-q", str(path)], capture_output=True).returncode
    except FileNotFoundError:
        return "⚠ git isn't installed"
    if code == 0:
        return f"✓ {Path(path).name} is ignored by git"
    if code == 1:
        return f"⚠ {Path(path).name} is NOT ignored by git: add it to .gitignore before your first commit"
    return "⚠ this folder isn't in a git repository yet: do Step 1.0"
