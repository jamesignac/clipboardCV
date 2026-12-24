"""Fetch public research assets. Run from project root."""
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

DATA = Path("data")
COCO = "https://huggingface.co/datasets/koppolusameer/basketball-coco-player-detection/resolve/8a749d327d8bd09245cfd400d244cd0018441a2c/train/"
GAMES = ("114086", "114099", "114169")
TRAIN = ("114086", "114099", "114234", "114243")
VALIDATION = ("178442", "179612")
TEST = ("114169", "184439", "188630", "191313")
MODELS = {
    "players": ("ortizeg/basketball-rfdetr-s-560/resolve/main/rfdetr_small_basketball_v2.onnx",
                "d1301dd9f80770518ab0529f9490ee6b82d4efb33df6a914dd69a5031984d8a2"),
    "court": ("MTerryJack/Element-PitchCalib-Basketball-Court/resolve/main/weights.onnx",
              "9c00051bd207f5b76c6e492f3672be8dd7cce5a217ab271e971378fca057d26d"),
}


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(path, url, digest=None):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists() or (digest and checksum(path) != digest):
        for i in range(3):
            try:
                with httpx.stream("GET", url, follow_redirects=True, timeout=90) as response:
                    response.raise_for_status()
                    with path.with_suffix(".part").open("wb") as out:
                        for block in response.iter_bytes():
                            out.write(block)
                if digest and checksum(path.with_suffix(".part")) != digest:
                    raise ValueError(f"Unexpected checksum for {path}")
                path.with_suffix(".part").replace(path)
                break
            except httpx.HTTPError:
                if i == 2:
                    raise
    if digest and checksum(path) != digest:
        raise ValueError(f"Unexpected checksum for {path}. Check the model source before using it.")


def selected(coco):
    # Keep all Golden State clips out of classifier optimization.
    holdout = [i for i in coco["images"] if i["file_name"].startswith("golden-state")]
    train = [i for i in coco["images"] if i not in holdout]
    return train[:160] + holdout[:32]


if __name__ == "__main__":
    tasks = sys.argv[1:] or ["models"]
    if "models" in tasks:
        for name, (url, digest) in MODELS.items():
            download(f"models/{name}.onnx", "https://huggingface.co/" + url, digest)
    if "sample" in tasks:
        download(DATA / "test.mp4", "https://huggingface.co/nvidia/NVIDIA-NemotronLabs-AI-for-Media-Sports-Basketball/resolve/main/media/basketball-clip1.mp4")
    if "actions" in tasks or "tactics" in tasks:
        for game in (TRAIN + VALIDATION + TEST if "tactics" in tasks else GAMES):
            url = f"SkillCorner/opendata-basketball/main/data/matches/{game}/{game}"
            download(DATA / f"{game}.json", f"https://raw.githubusercontent.com/{url}_dynamic_events.json")
            download(DATA / f"{game}.gz", f"https://media.githubusercontent.com/media/{url}_tracking_data.jsonl.gz")
    if "actions" in tasks:
        download(DATA / "cut-labels.zip", "https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0281467.s031")
    if "images" in tasks:
        download(DATA / "train.json", COCO + "_annotations.coco.json")
        imgs = selected(json.loads((DATA / "train.json").read_text()))
        def save(im):
            download(DATA / "images" / f"{im['id']}.jpg", COCO + im["file_name"])
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(save, imgs))
        print(f"Downloaded {len(imgs)} frames")
