"""
Standard demo test — mirrors tribe_demo.ipynb cells 4–8.

Runs TRIBE v2 on the Sintel trailer, prints preds shape and
a quick cognitive load score using the pipeline.

Usage:
    python run_demo.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Load .env (HF_TOKEN etc.)
from dotenv import load_dotenv
load_dotenv()

HF_TOKEN = os.environ.get("HF_TOKEN", "")
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    print(f"[+] HF_TOKEN loaded ({HF_TOKEN[:8]}...)")
else:
    print("[!] WARNING: HF_TOKEN not set — LLaMA 3.2 download may fail")

# Ensure ffmpeg binary is on PATH (uses imageio_ffmpeg's bundled copy)
try:
    import imageio_ffmpeg
    _ffmpeg_dir = str(Path(imageio_ffmpeg.get_ffmpeg_exe()).parent)
    os.environ["PATH"] = _ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
except ImportError:
    pass

CACHE_FOLDER = Path("./cache")
CACHE_FOLDER.mkdir(exist_ok=True)

# ── Step 1: Load TribeModel ──────────────────────────────────
print("\n[1/4] Loading TribeModel from facebook/tribev2 ...")
print("      (first run downloads ~1 GB checkpoint)")

from tribev2.demo_utils import TribeModel, download_file  # noqa: E402

model = TribeModel.from_pretrained(
    "facebook/tribev2",
    cache_folder=CACHE_FOLDER,
)
print("      Model loaded.")

# ── Step 2: Download Sintel trailer ─────────────────────────
print("\n[2/4] Downloading Sintel trailer (standard test video) ...")
video_path = CACHE_FOLDER / "sintel_trailer.mp4"
url = "https://download.blender.org/durian/trailer/sintel_trailer-480p.mp4"
if not video_path.exists() or video_path.stat().st_size == 0:
    download_file(url, video_path)
print(f"      Saved to {video_path} ({video_path.stat().st_size // 1024} KB)")

# ── Step 3: Build events dataframe & run inference ──────────
print("\n[3/4] Extracting events and running TRIBE v2 inference ...")
print("      (transcribes audio, extracts visual features, forward pass)")

df = model.get_events_dataframe(video_path=str(video_path))
print(f"      Events dataframe: {len(df)} rows, columns: {list(df.columns)}")

preds, segments = model.predict(events=df)
print(f"      preds shape: {preds.shape}  (n_timesteps × n_vertices)")
print(f"      segments:    {len(segments)} entries")

# ── Step 4: Run pipeline scoring ────────────────────────────
print("\n[4/4] Scoring cognitive load with the pipeline ...")

import numpy as np  # noqa: E402
from tribe_2.roi.atlas import ROIMapper  # noqa: E402
from tribe_2.scoring.cognitive_load import CognitiveLoadScorer  # noqa: E402

mapper = ROIMapper()
roi_means = mapper.get_mean_roi_activations(preds)
scorer = CognitiveLoadScorer()
scores = scorer.score(roi_means, content_meta={"title": "Sintel Trailer"})

print("\n  Cognitive Load Scores (Sintel Trailer):")
print(f"    Intrinsic  : {scores['intrinsic_load']:>3}/100")
print(f"    Extraneous : {scores['extraneous_load']:>3}/100")
print(f"    Germane    : {scores['germane_load']:>3}/100")
print(f"    Engagement : {scores['engagement']:>3}/100")

print("\n  ROI means (top 5 by activation):")
sorted_rois = sorted(roi_means.items(), key=lambda x: x[1], reverse=True)[:5]
for roi, val in sorted_rois:
    print(f"    {roi:<30} {val:.4f}")

print("\n[✓] Demo complete.")
