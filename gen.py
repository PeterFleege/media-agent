import base64
import io
import random
import string
from datetime import datetime
from pathlib import Path

import requests
from PIL import Image

def base64_decode(b64: str) -> Image.Image:
    png = base64.b64decode(b64)
    return Image.open(io.BytesIO(png))


def save_image(image: Image.Image, filename: str) -> str:
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return str(path)

def generate_random_filename(prefix: str = "qwen", ext: str = "png"):
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    rand = "".join(random.choices(string.ascii_lowercase + string.digits, k=3))
    return f"out/quickstart/{prefix}_{ts}_{rand}.{ext}"

class ImageGenerator:
    def __init__(
        self, endpoint: str, model: str, token: str | None = None, size: str = "1024x1024"
    ):
        self.endpoint = endpoint
        self.model = model
        self.token = token
        self.size = size  # 2.3 asks for the video's shape, 832x480

    def generate_image(self, prompt: str) -> Image.Image:
        request_data = {
            "model": self.model,
            "prompt": prompt,
            "size": self.size,
            "seed": 7,
            "response_format": "b64_json",
            "num_inference_steps": 20,
        }

        response = requests.post(
            f"{self.endpoint}/v1/images/generations",
            headers={"Authorization": f"Bearer {self.token}"} if self.token else {},
            json=request_data,
        )
        response.raise_for_status()
        response_json = response.json()

        b64 = response_json["data"][0]["b64_json"]
        return base64_decode(b64)

    def generate_image_tool(self, prompt: str) -> str:
        """
        Generate an illustration and save it, return the path.
        """
        png = self.generate_image(prompt)
        filename = generate_random_filename()
        return save_image(png, filename)