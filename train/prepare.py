"""Download FSboard clips from Kaggle, track the hand in each and keep only its landmarks.

    python train/prepare.py data                 # everything the model was trained and tested on
    python train/prepare.py data 2000            # stop after 2,000 training clips

FSboard is CC BY 4.0: https://www.kaggle.com/datasets/googleai/fsboard. Videos are deleted once read.
FSboard also ships ready-made landmarks, but in version 13 those files are scrambled: only 23 of each
hand's 63 numbers survive. Tracking the videos here also matches what the browser sees.
"""
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import av
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from features import FPS

URL = "https://www.kaggle.com/api/v1/datasets/download/googleai/fsboard/"
TRACKER = Path(__file__).resolve().parent.parent / "web/vendor/mediapipe/hand_landmarker.task"
EVALUATE = {"validation": 300, "test": 700}  # clips, picked at random


def fetch(path, target):
    for attempt in range(7):
        try:
            urllib.request.urlretrieve(URL + path.replace("/", "%2F"), target)
            return target
        except (urllib.error.URLError, OSError) as error:
            if getattr(error, "code", 0) == 404 or attempt == 6:
                raise
            time.sleep(5 * 2 ** attempt)


def track(video):
    """(frames, 21, 3) at FPS, as a right hand, NaN where no hand was found; x, y, z share one scale."""
    tracker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(TRACKER)), running_mode=vision.RunningMode.VIDEO, num_hands=1))
    times, points, lefts, following = [], [], 0, 0.0
    with tracker, av.open(str(video)) as file:
        stream = file.streams.video[0]
        stream.codec_context.thread_count = 1
        stream.codec_context.options = {"skip_loop_filter": "all"}  # faster; invisible once the frame is shrunk
        for frame in file.decode(stream):
            if times and frame.time < following - 0.01:
                continue
            following = frame.time + 1 / FPS
            image = frame.reformat(frame.width // 4, frame.height // 4, "rgb24", interpolation="FAST_BILINEAR").to_ndarray()
            image = np.ascontiguousarray(np.rot90(image, round(frame.rotation / 90) % 4))
            found = tracker.detect_for_video(mp.Image(mp.ImageFormat.SRGB, image), int(frame.time * 1000))
            times.append(frame.time)
            if found.hand_landmarks:
                aspect = image.shape[1] / image.shape[0]
                points.append([(p.x * aspect, p.y, p.z * aspect) for p in found.hand_landmarks[0]])
                lefts += 1 if found.handedness[0][0].category_name == "Left" else -1
            else:
                points.append(np.full((21, 3), np.nan))
    points = np.array(points, np.float32)
    if lefts > 0:
        points[..., 0] *= -1
    grid = np.arange(times[0], times[-1], 1 / FPS)
    after = np.searchsorted(times, grid).clip(1, len(times) - 1)
    times = np.array(times)
    part = ((grid - times[after - 1]) / (times[after] - times[after - 1])).clip(0, 1)[:, None, None]
    return (points[after - 1] * (1 - part) + points[after] * part).astype(np.float16)


def convert(video, target):
    try:
        np.save(target, track(video))
    finally:
        os.remove(video)


def choose(clips, split, limit):
    """Clips spelled with letters only, plus training clips that add the rare letters Q, X and Z."""
    rng, spelled = random.Random(0), lambda c: c["phrase"].lower()
    plain = [c for c in clips if re.fullmatch("[a-z ]+", spelled(c))]
    rng.shuffle(plain)
    if split != "train":
        return plain[:EVALUATE[split]]
    rare = [c for c in clips if re.fullmatch("[a-z ./-]*[./-][a-z ./-]*", spelled(c)) and re.search("[qxz]", spelled(c))]
    rng.shuffle(rare)
    mixed = []
    while plain:  # three plain clips, one rare one
        mixed += [plain.pop() for _ in range(min(3, len(plain)))] + ([rare.pop()] if rare else [])
    return mixed[:limit]


def main(folder, limit=None):
    slots = threading.Semaphore(12)  # videos on disk at once
    with ProcessPoolExecutor(os.cpu_count()) as trackers, ThreadPoolExecutor(6) as downloads:
        for split in ("validation", "test", "train"):
            (folder / split).mkdir(parents=True, exist_ok=True)
            table = folder / f"{split}.json"
            if not table.exists():
                fetch(f"daun_v3/metadata/daun_v3-{split}.json", folder / "table.part").rename(table)
            wanted = choose(json.loads(table.read_text()), split, limit)
            start, count = time.time(), 0

            def finished(job):
                nonlocal count
                slots.release()
                count += 1
                if job.exception():
                    print("skipped:", job.exception(), flush=True)
                if count % 100 == 0:
                    print(f"{split} {count}/{len(wanted)}, {(time.time() - start) / count:.2f}s each", flush=True)

            def handle(clip):
                name = clip["clipFilename"]
                target = folder / split / name.replace(".mp4", ".npy")
                if target.exists():
                    return
                slots.acquire()
                try:
                    video = fetch(f"daun_v3/video_clips/daun_v3-{split}/{name}", folder / name)
                    trackers.submit(convert, video, target).add_done_callback(finished)
                except OSError as error:
                    slots.release()
                    print("skipped:", name, error, flush=True)

            list(downloads.map(handle, wanted))


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else None)
