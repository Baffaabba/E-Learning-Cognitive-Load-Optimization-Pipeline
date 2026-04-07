"""
TribeInferenceEngine — wraps facebook/tribev2 TribeModel.

Accepts a path to a video, audio, or text file and returns:
  - preds    : np.ndarray of shape (n_timesteps, n_vertices)
               Predicted fMRI activations on the fsaverage5 cortical surface
               (~20,484 vertices, 1 TR = 1 second).
  - segments : list of Segment objects with stimulus metadata per timestep.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

_log = logging.getLogger(__name__)


class TribeInferenceEngine:
    """Thin wrapper around TribeModel for the e-learning pipeline.

    Parameters
    ----------
    cache_folder:
        Directory used by TribeModel to cache the downloaded checkpoint
        (~1 GB on first run). Defaults to ``./cache``.
    hf_token:
        HuggingFace token required to access the gated LLaMA 3.2 weights
        that TRIBE v2 uses internally. If *None*, the value of the
        ``HF_TOKEN`` environment variable is used.
    device:
        PyTorch device string (``"cuda"``, ``"cpu"``, …). If *None*,
        CUDA is used when available, otherwise CPU.
    """

    def __init__(
        self,
        cache_folder: str | Path = "./cache",
        hf_token: str | None = None,
        device: str | None = None,
    ) -> None:
        self.cache_folder = Path(cache_folder)
        self._hf_token = hf_token
        self._device = device
        self._model = None  # lazy-loaded on first call to run()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self, file_path: str | Path
    ) -> tuple[np.ndarray, list]:
        """Predict cortical activations for a content file.

        Supports ``.mp4`` / ``.avi`` / ``.mov`` (video),
        ``.wav`` / ``.mp3`` / ``.flac`` (audio),
        and ``.txt`` (text — converted to TTS internally by TRIBE v2).

        Returns
        -------
        preds : np.ndarray, shape (n_timesteps, n_vertices)
        segments : list
            One entry per timestep; contains stimulus metadata used for
            visualisation and LLM prompting.
        """
        self._ensure_model_loaded()
        assert self._model is not None
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"Content file not found: {file_path}")

        _log.info("Running TRIBE v2 inference on: %s", file_path)
        df = self._build_events(file_path)
        preds, segments = self._model.predict(events=df)
        _log.info("Inference complete — preds shape: %s", preds.shape)
        return preds, segments

    def visualize(
        self,
        preds: np.ndarray,
        segments: list,
        n_timesteps: int = 15,
        **kwargs,
    ):
        """Render brain surface plot for the first *n_timesteps* predictions.

        Requires the ``tribev2[plotting]`` extra and a display environment.
        Keyword arguments are forwarded to ``PlotBrain.plot_timesteps``.
        """
        from tribev2.plotting import PlotBrain  # noqa: PLC0415

        plotter = PlotBrain(mesh="fsaverage5")
        defaults = dict(cmap="fire", norm_percentile=99, vmin=0.6,
                        alpha_cmap=(0, 0.2), show_stimuli=True)
        defaults.update(kwargs)
        return plotter.plot_timesteps(
            preds[:n_timesteps], segments=segments[:n_timesteps], **defaults
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_model_loaded(self) -> None:
        if self._model is not None:
            return

        import os  # noqa: PLC0415

        from tribev2.demo_utils import TribeModel  # noqa: PLC0415

        token = self._hf_token or os.environ.get("HF_TOKEN")
        if token:
            os.environ.setdefault("HF_TOKEN", token)

        _log.info("Loading TribeModel from facebook/tribev2 (cache: %s) ...", self.cache_folder)
        self.cache_folder.mkdir(parents=True, exist_ok=True)
        self._model = TribeModel.from_pretrained(
            "facebook/tribev2",
            cache_folder=self.cache_folder,
        )
        _log.info("TribeModel loaded.")

    def _build_events(self, file_path: Path):
        """Dispatch to the correct TribeModel helper based on file extension."""
        assert self._model is not None
        suffix = file_path.suffix.lower()
        video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
        text_exts = {".txt", ".md"}
        path_str = str(file_path)

        if suffix in video_exts:
            return self._model.get_events_dataframe(video_path=path_str)
        elif suffix in text_exts:
            return self._model.get_events_dataframe(text_path=path_str)
        else:
            # Treat everything else as audio
            return self._model.get_events_dataframe(audio_path=path_str)
