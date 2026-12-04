"""Event handler for clients of the server."""

import logging
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple, Union

import faster_whisper
import numpy as np

from .const import Transcriber
from .device import ctranslate2_device
from .languages import whisper_language

_LOGGER = logging.getLogger(__name__)


class FasterWhisperTranscriber(Transcriber):
    """Event handler for clients."""

    def __init__(
        self,
        model_id: str,
        cache_dir: Union[str, Path],
        local_files_only: bool = False,
        device: str = "cpu",
        compute_type: str = "default",
        cpu_threads: int = 4,
        vad_parameters: Optional[Dict[str, Any]] = None,
        task: Optional[str] = None,
    ) -> None:
        self.vad_filter = vad_parameters is not None
        self.vad_parameters = vad_parameters
        self.task = task

        # CTranslate2 takes the GPU ordinal separately, so "cuda:1" has to be
        # split into device + device_index.
        ct2_device, ct2_device_index = ctranslate2_device(device)
        extra_args: Dict[str, Any] = {}
        if ct2_device_index is not None:
            extra_args["device_index"] = ct2_device_index

        self.model = faster_whisper.WhisperModel(
            model_id,
            download_root=str(cache_dir),
            local_files_only=local_files_only,
            device=ct2_device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            **extra_args,
        )

    def count_prompt_tokens(self, text: str) -> Optional[int]:
        tokenizer = getattr(self.model, "hf_tokenizer", None)
        if tokenizer is None:
            return None

        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    def transcribe(
        self,
        wav_path: Union[str, Path],
        language: Optional[str],
        beam_size: int = 5,
        initial_prompt: Optional[str] = None,
    ) -> str:

        kwargs = {
            "beam_size": beam_size,
            "language": whisper_language(language),
            "initial_prompt": initial_prompt,
            "vad_filter": self.vad_filter,
            "vad_parameters": self.vad_parameters,
        }
        if self.task:
            kwargs["task"] = self.task

        segments, _info = self.model.transcribe(str(wav_path), **kwargs)
        text = " ".join(segment.text for segment in segments)
        return text

    def transcribe_segments(
        self,
        audio: np.ndarray,
        language: Optional[str],
        task: Optional[str] = None,
        beam_size: int = 5,
        initial_prompt: Optional[str] = None,
        vad_filter: bool = True,
    ) -> Tuple[Iterable[Any], Any]:
        """Transcribe 16 kHz mono float32 audio, keeping segment timestamps.

        Used by the HTTP API, which needs the timing that transcribe() throws
        away. Returns faster-whisper's lazy segment generator and its info, so
        the work happens as the caller iterates.
        """
        return self.model.transcribe(
            audio,
            beam_size=beam_size,
            language=whisper_language(language),
            task=task or self.task or "transcribe",
            initial_prompt=initial_prompt,
            vad_filter=vad_filter,
            vad_parameters=self.vad_parameters,
        )

    def detect_language(
        self, audio: np.ndarray, vad_filter: bool = True
    ) -> Tuple[Optional[str], float]:
        """Detect the spoken language, or (None, 0.0) when there is no speech.

        With vad_filter the detector listens to the first stretch of actual
        speech instead of the first 30 seconds, which in a film is often a logo
        and a score.
        """
        try:
            language, probability, _all = self.model.detect_language(
                audio=audio,
                vad_filter=vad_filter,
                vad_parameters=self.vad_parameters,
            )
        except ValueError:
            # collect_chunks() concatenates nothing when the VAD finds no speech.
            return None, 0.0

        return language, float(probability)
