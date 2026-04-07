# TRIBE v2 — E-Learning Cognitive Load Optimization Pipeline

Wraps **[facebook/tribev2](https://github.com/facebookresearch/tribev2)** — a deep multimodal brain encoding model that predicts fMRI-like cortical activations from video, audio, and text — into a five-prompt e-learning analysis pipeline.

Given a raw lesson file, the pipeline:
1. Runs TRIBE v2 to get predicted brain activations (LLaMA 3.2 + V-JEPA2 + Wav2Vec-BERT internally)
2. Maps ~20 k cortical vertices → 11 named brain ROIs (Schaefer 2018 atlas)
3. Scores **Intrinsic / Extraneous / Germane** cognitive load (0–100)
4. Compares content variants (A/B), adapts to learner profiles, and optimises curriculum sequencing
5. Optionally calls an LLM (GPT-4o / Claude 3.5) to generate structured design recommendations

---

## Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.13 | Tested with CPython 3.13.11 |
| CPU or GPU | CPU works (slower — expect ~2–3 min load time on NTFS/WSL2). CUDA GPU recommended for production use |
| `HF_TOKEN` | HuggingFace token required to access **LLaMA 3.2** weights used internally by TRIBE v2 — [request access here](https://huggingface.co/meta-llama/Llama-3.2-1B) |
| `ffmpeg` | Required by WhisperX for audio decoding — see install note below |
| `OPENAI_API_KEY` **or** `ANTHROPIC_API_KEY` | Optional — enables qualitative design recommendations. Without it the pipeline runs in quantitative-only mode |

Create a `.env` file at the repo root (never commit this):

```
HF_TOKEN=hf_...
OPENAI_API_KEY=sk-...        # or ANTHROPIC_API_KEY=...
```

> **WSL2 note:** if you keep the venv on an NTFS mount (`/mnt/...`), first-run torch import takes ~2–3 minutes due to NTFS page-cache behaviour. Subsequent runs are faster.

---

## Install

```bash
git clone https://github.com/your-org/tribe_2.git
cd tribe_2

# Create venv and install
uv venv --python 3.13
source .venv/bin/activate          # Windows (WSL2): source .venv/bin/activate
                                   # Windows (cmd):  .venv\Scripts\activate

uv pip install -e .

# With dev/test extras (pytest, ipykernel)
uv pip install -e ".[dev]"
```

### ffmpeg

WhisperX requires `ffmpeg` to decode audio. Install the system package **or** let the bundled `imageio-ffmpeg` binary serve as a fallback (already pulled in by `moviepy`):

```bash
# Ubuntu / WSL2
sudo apt-get install -y ffmpeg

# macOS
brew install ffmpeg
```

The demo script (`run_demo.py`) automatically adds the `imageio-ffmpeg` bundled binary to `PATH` as a fallback if the system `ffmpeg` is absent.

---

## Quick demo

```bash
source .venv/bin/activate
python run_demo.py
```

On first run this will:
- Load the 1 GB TRIBE v2 checkpoint from `~/.cache/huggingface/hub/`
- Download the Sintel trailer (~4 MB) to `./cache/sintel_trailer.mp4`
- Transcribe audio with WhisperX (large-v3, CPU int8)
- Run the full inference + scoring pipeline
- Print cognitive load scores to stdout

Expected output:

```
[+] HF_TOKEN loaded (hf_xSYgk...)

[1/4] Loading TribeModel from facebook/tribev2 ...
      Model loaded.

[2/4] Downloading Sintel trailer (standard test video) ...
      Saved to cache/sintel_trailer.mp4 (4269 KB)

[3/4] Extracting events and running TRIBE v2 inference ...

[4/4] Scoring cognitive load with the pipeline ...

  Cognitive Load Scores (Sintel Trailer):
    Intrinsic  :  XX/100
    Extraneous :  XX/100
    Germane    :  XX/100
    Engagement :  XX/100

  ROI means (top 5 by activation):
    ...

[✓] Demo complete.
```

---

## Python API

```python
from tribe_2.pipeline import ELearningOptimizationPipeline
from tribe_2.scoring.curriculum import CourseModule

# Initialise (downloads ~1 GB model checkpoint on first run)
pipeline = ELearningOptimizationPipeline(cache_folder="./cache")

# ── Prompt 1 & 2: single variant analysis ──────────────────────────────────
report = pipeline.analyze_variant(
    "lesson.mp4",
    metadata={
        "subject": "Introduction to Python for beginners",
        "format": "Animated explainer video, 6 minutes",
        "visual_style": "High-contrast slides with moving code blocks",
        "audio": "Male narrator, ~140 WPM, background music",
        "text_on_screen": "Dense bullet points, 10 lines per slide",
        "learner_profile": "Adult beginners, no prior coding experience",
    },
)
print(report["cognitive_load_scores"])
# → {"intrinsic_load": 52, "extraneous_load": 71, "germane_load": 38, "engagement": 42}
print(report["llm_analysis"])  # structured JSON design recommendations

# ── Prompt 3: A/B comparison ────────────────────────────────────────────────
ab = pipeline.compare_variants(
    file_a="version_a.mp4", meta_a={"style": "animated"},
    file_b="version_b.mp4", meta_b={"style": "talking head"},
    objective="Learner can write a for-loop from memory after one viewing",
)
print(ab["quantitative_comparison"]["winner"])    # "A", "B", or "tie"
print(ab["quantitative_comparison"]["confidence"])  # 0–100

# ── Prompt 4: learner profile personalisation ───────────────────────────────
personalised = pipeline.personalize(
    "lesson.mp4",
    learner_profile={
        "age_group": "55–65",
        "primary_language": "Yoruba speaker, English as second language",
        "cognitive_trait": "ADHD, high visual processing preference",
        "prior_knowledge_level": "Intermediate — has taken 3 prior modules",
    },
)
print(personalised["adaptation_report"]["preferred_modality"])
print(personalised["adaptation_report"]["adaptation_plan"])

# ── Prompt 5: curriculum sequencing ─────────────────────────────────────────
modules = [
    CourseModule("1. Variables & Types",  duration_minutes=12, intrinsic_load=40, extraneous_load=25, germane_load=50),
    CourseModule("2. Control Flow",       duration_minutes=14, intrinsic_load=55, extraneous_load=30, germane_load=45),
    CourseModule("3. Functions & Scope",  duration_minutes=18, intrinsic_load=72, extraneous_load=38, germane_load=38),
    CourseModule("4. Lists & Dicts",      duration_minutes=15, intrinsic_load=60, extraneous_load=28, germane_load=48),
    CourseModule("5. Mini Project",       duration_minutes=20, intrinsic_load=55, extraneous_load=20, germane_load=65),
]
curriculum = pipeline.optimize_curriculum(modules)
print(curriculum["improvement_summary"])
# → {"original_peak_fatigue_pct": 48.2, "optimized_peak_fatigue_pct": 31.4, ...}
for entry in curriculum["optimized_sequence"]:
    print(f"{entry['position']}. {entry['title']} — {entry['rationale']}")
```

---

## CLI usage

```bash
source .venv/bin/activate

# Analyse a single content file (video, audio, or text)
tribe2 analyze path/to/lesson.mp4 --subject "Intro to Python"

# Compare two variants head-to-head
tribe2 compare variant_a.mp4 variant_b.mp4 \
    --objective "Learner can write a for-loop from memory after one viewing"

# Disable LLM layer (quantitative scores only — no API key needed)
tribe2 analyze lesson.txt --no-llm

# Save output to a JSON file instead of stdout
tribe2 analyze lesson.mp4 --output report.json
```

### Supported input formats

| Extension | Modality | Notes |
|---|---|---|
| `.mp4` `.avi` `.mov` `.mkv` `.webm` | Video | Audio extracted and transcribed automatically via WhisperX |
| `.wav` `.mp3` `.flac` | Audio | Transcribed via WhisperX |
| `.txt` `.md` | Text | Converted to TTS (gTTS) internally, then transcribed for word timing |

---

## Jupyter Notebook

Open **[tribe_demo.ipynb](tribe_demo.ipynb)** for an end-to-end walkthrough of all five prompts with narrative explanations and runnable cells.

```bash
source .venv/bin/activate
jupyter lab tribe_demo.ipynb
# or open in VS Code and select the .venv Python 3.13 kernel
```

The notebook covers:
- Section 1 — Environment setup & key verification
- Section 2 — Sample content download (Sintel trailer + text variants)
- **Prompt 1 & 2** — Single variant cognitive load analysis + LLM design suggestions
- **Prompt 3** — A/B comparison: dense/technical vs narrative/conversational
- **Prompt 4** — Learner profile personalisation (55–65, ADHD, L2 English)
- **Prompt 5** — 7-module curriculum re-sequencing with ACC fatigue model
- Section 4 — Brain surface visualisation (fsaverage5, fire colormap)

---

## Tests

```bash
source .venv/bin/activate
pytest tests/ -v
```

37/37 tests pass across:

| Test file | Coverage |
|---|---|
| `tests/test_cognitive_load.py` | `CognitiveLoadScorer`, ROI mapping, score clamping |
| `tests/test_curriculum.py` | `CurriculumSequencer`, fatigue model, resequencing |
| `tests/test_llm_parsing.py` | LLM JSON extraction, fallback parsing |
| `tests/test_atlas_fallback.py` | `ROIMapper` Schaefer atlas with fallback labels |

---

## Architecture

```
Content File (video / audio / text)
        ↓
  TribeInferenceEngine          tribe_2/inference.py
  preds: (n_timesteps, ~20 484 vertices)
        ↓
  ROIMapper (Schaefer 2018)     tribe_2/roi/atlas.py
  11 named regions → mean activations
        ↓
  CognitiveLoadScorer           tribe_2/scoring/cognitive_load.py  ← Prompts 1–2
  ABComparisonEngine            tribe_2/scoring/ab_comparison.py   ← Prompt 3
  LearnerProfileAdapter         tribe_2/scoring/personalization.py ← Prompt 4
  CurriculumSequencer           tribe_2/scoring/curriculum.py      ← Prompt 5
        ↓
  LLMAdvisor (gpt-4o / claude-3.5-sonnet)   tribe_2/llm.py
  → structured JSON design recommendations
```

### Brain ROIs and cognitive load mapping

| ROI | Load dimension |
|---|---|
| dlPFC, Broca's area | Intrinsic (working memory + language complexity) |
| rSTS, Precuneus, DMN/DAN ratio | Extraneous (sensory noise + mind-wandering) |
| Parahippocampal gyrus, DAN | Germane (schema formation + focused attention) |
| ACC | Fatigue monitoring (Prompt 5 sequencer) |

---

## Environment variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `HF_TOKEN` | Yes | — | HuggingFace token for LLaMA 3.2 inside TRIBE v2 |
| `OPENAI_API_KEY` | No* | — | OpenAI key for LLM advisor |
| `ANTHROPIC_API_KEY` | No* | — | Anthropic key (alternative to OpenAI) |
| `TRIBE_LLM_BACKEND` | No | auto-detect | `"openai"` or `"anthropic"` |
| `TRIBE_LLM_MODEL` | No | `gpt-4o` / `claude-3-5-sonnet-20241022` | Override LLM model name |

*At least one LLM key is needed for qualitative design recommendations. Quantitative scores are always available without one.
