"""HTTP API for subtitle tools, served from the same process as Wyoming.

Speaks the subset of whisper-asr-webservice that Bazarr's Whisper provider
calls: ``POST /asr`` (returns SRT) and ``POST /detect-language``. It uses the
transcriber the Wyoming server already loaded, so a second API costs no second
copy of the model.

Memory is the constraint this is written around. Bazarr uploads a whole
film's audio as raw 16 kHz mono s16le, which is ~230 MB for two hours and
~460 MB as the float32 faster-whisper wants. So the upload is streamed to a
temp file, memory-mapped, and transcribed in windows that are converted to
float32 one at a time.
"""

import asyncio
import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from aiohttp import web

from .faster_whisper_handler import FasterWhisperTranscriber
from .models import ModelLoader

_LOGGER = logging.getLogger(__name__)

SAMPLE_RATE = 16000

# One window per transcribe() call: ~77 MB as float32.
CHUNK_SECONDS = 1200
# A window ends at the quietest moment in its last SNAP_SECONDS, so a cut falls
# in a pause and not through a word.
SNAP_SECONDS = 60
SNAP_FRAME_SECONDS = 0.25

# shortcut: language detection only listens to the first 10 minutes of speech,
# so a film whose first 10 minutes have none reports "und". Raise it if that
# shows up in practice.
DETECT_SECONDS = 600

_UPLOAD_CHUNK = 1 << 20

# Whisper's language codes. Bazarr tries the code first and only falls back to
# the name for codes that are not ISO 639-1, so these need to be right for those.
LANGUAGE_NAMES: Dict[str, str] = {
    "en": "english",
    "zh": "chinese",
    "de": "german",
    "es": "spanish",
    "ru": "russian",
    "ko": "korean",
    "fr": "french",
    "ja": "japanese",
    "pt": "portuguese",
    "tr": "turkish",
    "pl": "polish",
    "ca": "catalan",
    "nl": "dutch",
    "ar": "arabic",
    "sv": "swedish",
    "it": "italian",
    "id": "indonesian",
    "hi": "hindi",
    "fi": "finnish",
    "vi": "vietnamese",
    "he": "hebrew",
    "uk": "ukrainian",
    "el": "greek",
    "ms": "malay",
    "cs": "czech",
    "ro": "romanian",
    "da": "danish",
    "hu": "hungarian",
    "ta": "tamil",
    "no": "norwegian",
    "th": "thai",
    "ur": "urdu",
    "hr": "croatian",
    "bg": "bulgarian",
    "lt": "lithuanian",
    "la": "latin",
    "mi": "maori",
    "ml": "malayalam",
    "cy": "welsh",
    "sk": "slovak",
    "te": "telugu",
    "fa": "persian",
    "lv": "latvian",
    "bn": "bengali",
    "sr": "serbian",
    "az": "azerbaijani",
    "sl": "slovenian",
    "kn": "kannada",
    "et": "estonian",
    "mk": "macedonian",
    "br": "breton",
    "eu": "basque",
    "is": "icelandic",
    "hy": "armenian",
    "ne": "nepali",
    "mn": "mongolian",
    "bs": "bosnian",
    "kk": "kazakh",
    "sq": "albanian",
    "sw": "swahili",
    "gl": "galician",
    "mr": "marathi",
    "pa": "punjabi",
    "si": "sinhala",
    "km": "khmer",
    "sn": "shona",
    "yo": "yoruba",
    "so": "somali",
    "af": "afrikaans",
    "oc": "occitan",
    "ka": "georgian",
    "be": "belarusian",
    "tg": "tajik",
    "sd": "sindhi",
    "gu": "gujarati",
    "am": "amharic",
    "yi": "yiddish",
    "lo": "lao",
    "uz": "uzbek",
    "fo": "faroese",
    "ht": "haitian creole",
    "ps": "pashto",
    "tk": "turkmen",
    "nn": "nynorsk",
    "mt": "maltese",
    "sa": "sanskrit",
    "lb": "luxembourgish",
    "my": "myanmar",
    "bo": "tibetan",
    "tl": "tagalog",
    "mg": "malagasy",
    "as": "assamese",
    "tt": "tatar",
    "haw": "hawaiian",
    "ln": "lingala",
    "ha": "hausa",
    "ba": "bashkir",
    "jw": "javanese",
    "su": "sundanese",
    "yue": "cantonese",
}

Samples = Union[np.ndarray, "np.memmap[Any, Any]"]


def format_timestamp(seconds: float) -> str:
    """Format seconds as an SRT timestamp, HH:MM:SS,mmm."""
    millis = max(0, round(seconds * 1000))
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def to_srt(cues: Sequence[Tuple[float, float, str]]) -> str:
    """Render (start, end, text) cues as SRT, skipping cues with no text."""
    blocks: List[str] = []
    for start, end, text in cues:
        text = text.strip()
        if not text:
            continue
        blocks.append(
            f"{len(blocks) + 1}\n"
            f"{format_timestamp(start)} --> {format_timestamp(end)}\n"
            f"{text}\n"
        )
    return "\n".join(blocks)


def to_float32(window: Samples) -> np.ndarray:
    """Convert a slice of int16 PCM (or already-float audio) to float32."""
    if window.dtype == np.int16:
        return np.asarray(window, dtype=np.float32) / 32768.0
    return np.asarray(window, dtype=np.float32)


def plan_chunks(
    samples: Samples,
    chunk_seconds: float = CHUNK_SECONDS,
    snap_seconds: float = SNAP_SECONDS,
) -> List[Tuple[int, int]]:
    """Split audio into (start, end) sample windows, cutting at quiet moments.

    Every window but the last is about ``chunk_seconds`` long and ends at the
    lowest-energy frame within its final ``snap_seconds``.
    """
    total = len(samples)
    chunk = int(chunk_seconds * SAMPLE_RATE)
    snap = min(int(snap_seconds * SAMPLE_RATE), chunk // 2)
    frame = max(1, int(SNAP_FRAME_SECONDS * SAMPLE_RATE))

    windows: List[Tuple[int, int]] = []
    start = 0
    while start < total:
        end = start + chunk
        if end >= total:
            windows.append((start, total))
            break

        region_start = end - snap
        region = to_float32(samples[region_start:end])
        frames = len(region) // frame
        if frames > 1:
            energy = np.square(region[: frames * frame]).reshape(frames, frame)
            quietest = int(np.argmin(energy.mean(axis=1)))
            end = region_start + quietest * frame + frame // 2

        windows.append((start, end))
        start = end

    return windows


def transcribe_samples(
    transcriber: FasterWhisperTranscriber,
    samples: Samples,
    language: Optional[str],
    task: Optional[str],
    initial_prompt: Optional[str],
    vad_filter: bool,
    chunk_seconds: float = CHUNK_SECONDS,
    *,
    cancel: threading.Event,
) -> List[Tuple[float, float, str]]:
    """Transcribe audio window by window and return timed cues. Blocking."""
    cues: List[Tuple[float, float, str]] = []
    windows = plan_chunks(samples, chunk_seconds)

    for index, (start, end) in enumerate(windows, start=1):
        if cancel.is_set():
            break

        offset = start / SAMPLE_RATE
        segments, info = transcriber.transcribe_segments(
            to_float32(samples[start:end]),
            language,
            task=task,
            initial_prompt=initial_prompt,
            vad_filter=vad_filter,
        )

        # Pin the language found in the first window, so a window of music or
        # effects cannot flip the rest of the film to another language.
        if language is None and getattr(info, "language", None):
            language = info.language

        for segment in segments:
            if cancel.is_set():
                break
            cues.append((offset + segment.start, offset + segment.end, segment.text))

        _LOGGER.info(
            "Transcribed window %s/%s (%s cues so far)", index, len(windows), len(cues)
        )

    return cues


def detect_samples(
    transcriber: FasterWhisperTranscriber, samples: Samples
) -> Tuple[Optional[str], float]:
    """Detect the language from the start of the audio. Blocking."""
    head = to_float32(samples[: DETECT_SECONDS * SAMPLE_RATE])
    return transcriber.detect_language(head)


def _bool_param(value: Optional[str], default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


async def _receive_audio(request: web.Request) -> Path:
    """Stream the ``audio_file`` multipart field to a temp file."""
    if not request.content_type.startswith("multipart/"):
        raise web.HTTPBadRequest(text="Expected a multipart/form-data upload")

    reader = await request.multipart()
    handle, name = tempfile.mkstemp(prefix="http-asr-", suffix=".audio")
    path = Path(name)
    try:
        with os.fdopen(handle, "wb") as out:
            found = False
            while True:
                part = await reader.next()
                if part is None:
                    break
                # BodyPartReader has .name and .read_chunk; nested readers do not.
                if getattr(part, "name", None) != "audio_file":
                    await part.release()  # type: ignore[union-attr]
                    continue
                found = True
                while True:
                    data = await part.read_chunk(_UPLOAD_CHUNK)  # type: ignore[union-attr]
                    if not data:
                        break
                    await asyncio.to_thread(out.write, data)
        if not found:
            raise web.HTTPBadRequest(text="Missing 'audio_file' field")
    except BaseException:
        path.unlink(missing_ok=True)
        raise

    return path


def _load_samples(path: Path, encoded: bool) -> Samples:
    """Open the uploaded audio. Raw s16le is mapped, not read into memory."""
    if encoded:
        from faster_whisper import (  # pylint: disable=import-outside-toplevel
            decode_audio,
        )

        return decode_audio(str(path))

    size = path.stat().st_size - (path.stat().st_size % 2)
    if size == 0:
        raise web.HTTPBadRequest(text="Empty audio")

    return np.memmap(path, dtype=np.int16, mode="r", shape=(size // 2,))


async def _transcriber(request: web.Request) -> FasterWhisperTranscriber:
    loader: ModelLoader = request.app["loader"]
    transcriber = await loader.load_transcriber()
    if not isinstance(transcriber, FasterWhisperTranscriber):
        raise web.HTTPNotImplemented(
            text="The HTTP API needs the faster-whisper backend"
        )
    return transcriber


async def _run_blocking(func: Any, *args: Any) -> Any:
    """Run func in a thread with a trailing cancel event, set if the client leaves.

    The thread stops at its next segment, not instantly.
    """
    cancel = threading.Event()
    try:
        return await asyncio.to_thread(func, *args, cancel=cancel)
    except asyncio.CancelledError:
        cancel.set()
        raise


async def handle_asr(request: web.Request) -> web.Response:
    """POST /asr: transcribe or translate the uploaded audio to SRT."""
    query = request.query
    output = query.get("output", "srt")
    if output not in ("srt", "txt"):
        raise web.HTTPBadRequest(text="output must be srt or txt")

    task = query.get("task", "transcribe")
    if task not in ("transcribe", "translate"):
        raise web.HTTPBadRequest(text="task must be transcribe or translate")

    language = query.get("language") or None
    initial_prompt = query.get("initial_prompt") or None
    vad_filter = _bool_param(query.get("vad_filter"), True)
    encoded = _bool_param(query.get("encode"), True)
    chunk_seconds: float = request.app["chunk_seconds"]

    path = await _receive_audio(request)
    try:
        samples = _load_samples(path, encoded)
        transcriber = await _transcriber(request)

        # One HTTP job at a time, so two films do not split the CPU. This lock
        # is not shared with Wyoming: Home Assistant is never made to wait for a
        # film, but the two do compete for CPU while one runs.
        async with request.app["lock"]:
            _LOGGER.info("ASR %s: %.0f s of audio", task, len(samples) / SAMPLE_RATE)
            cues = await _run_blocking(
                transcribe_samples,
                transcriber,
                samples,
                language,
                task,
                initial_prompt,
                vad_filter,
                chunk_seconds,
            )
    finally:
        # The memmap holds the file open, but unlink is safe on Linux.
        path.unlink(missing_ok=True)

    if output == "txt":
        body = "\n".join(text.strip() for _, _, text in cues if text.strip())
    else:
        body = to_srt(cues)

    return web.Response(text=body, content_type="text/plain", charset="utf-8")


async def handle_detect_language(request: web.Request) -> web.Response:
    """POST /detect-language: report the spoken language of the audio."""
    encoded = _bool_param(request.query.get("encode"), True)

    path = await _receive_audio(request)
    try:
        samples = _load_samples(path, encoded)
        transcriber = await _transcriber(request)

        async with request.app["lock"]:
            language, confidence = await asyncio.to_thread(
                detect_samples, transcriber, samples
            )
    finally:
        path.unlink(missing_ok=True)

    if not language:
        return web.json_response(
            {"detected_language": "", "language_code": "und", "confidence": 0.0}
        )

    return web.json_response(
        {
            "detected_language": LANGUAGE_NAMES.get(language, language),
            "language_code": language,
            "confidence": confidence,
        }
    )


def build_app(
    loader: ModelLoader, chunk_seconds: float = CHUNK_SECONDS
) -> web.Application:
    """Build the aiohttp application."""
    app = web.Application()
    app["loader"] = loader
    app["chunk_seconds"] = chunk_seconds
    app["lock"] = asyncio.Lock()
    app.router.add_post("/asr", handle_asr)
    app.router.add_post("/detect-language", handle_detect_language)
    return app


async def start_http_server(loader: ModelLoader, host: str, port: int) -> web.AppRunner:
    """Start the HTTP API and return its runner."""
    # handler_cancellation: abandon a job when Bazarr times out and disconnects.
    runner = web.AppRunner(build_app(loader), handler_cancellation=True)
    await runner.setup()
    await web.TCPSite(runner, host, port).start()
    _LOGGER.info("HTTP API listening on %s:%s", host, port)
    return runner
