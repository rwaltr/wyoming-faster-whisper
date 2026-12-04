"""Tests for the Bazarr-facing HTTP API."""

from types import SimpleNamespace
from typing import Any, List, Optional, Tuple

import numpy as np
import pytest
from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer

from wyoming_faster_whisper import http_api
from wyoming_faster_whisper.faster_whisper_handler import FasterWhisperTranscriber
from wyoming_faster_whisper.http_api import (
    SAMPLE_RATE,
    build_app,
    format_timestamp,
    plan_chunks,
    to_srt,
)


class FakeTranscriber(FasterWhisperTranscriber):
    """Records calls and returns canned segments. Skips loading a model."""

    def __init__(
        self, language: Optional[str] = "en"
    ) -> None:  # pylint: disable=super-init-not-called
        self.calls: List[dict] = []
        self.detected: Tuple[Optional[str], float] = (language, 0.97)
        self.info_language = language

    def transcribe_segments(self, audio: Any, language: Any, **kwargs: Any):  # type: ignore[override]
        self.calls.append({"samples": len(audio), "language": language, **kwargs})
        segments = [
            SimpleNamespace(start=0.5, end=2.0, text=" Hello there."),
            SimpleNamespace(start=2.5, end=4.25, text=" General Kenobi."),
        ]
        return iter(segments), SimpleNamespace(language=self.info_language)

    def detect_language(self, audio: Any, vad_filter: bool = True):  # type: ignore[override]
        self.calls.append({"detect_samples": len(audio)})
        return self.detected


class FakeLoader:
    def __init__(self, transcriber: Any) -> None:
        self.transcriber = transcriber

    async def load_transcriber(self, language: Optional[str] = None) -> Any:
        return self.transcriber


def pcm(seconds: float, amplitude: int = 1000) -> bytes:
    """Raw s16le, 16 kHz mono, as Bazarr sends it with encode=false."""
    return (np.ones(int(seconds * SAMPLE_RATE), dtype=np.int16) * amplitude).tobytes()


def form(audio: bytes, field: str = "audio_file") -> FormData:
    data = FormData()
    data.add_field(
        field, audio, filename="a.pcm", content_type="application/octet-stream"
    )
    return data


@pytest.fixture
async def client():
    fake = FakeTranscriber()
    async with TestClient(TestServer(build_app(FakeLoader(fake)))) as http:  # type: ignore[arg-type]
        http.fake = fake  # type: ignore[attr-defined]
        yield http


def test_format_timestamp() -> None:
    assert format_timestamp(0) == "00:00:00,000"
    assert format_timestamp(3661.0075) == "01:01:01,008"
    # Never negative: a segment that VAD trimmed before zero must not break SRT.
    assert format_timestamp(-0.4) == "00:00:00,000"


def test_to_srt_numbers_cues_and_skips_empty_text() -> None:
    srt = to_srt([(0, 1.5, " one "), (2, 3, "   "), (4, 5, "two")])
    assert srt == (
        "1\n00:00:00,000 --> 00:00:01,500\none\n\n"
        "2\n00:00:04,000 --> 00:00:05,000\ntwo\n"
    )


def test_plan_chunks_short_audio_is_one_window() -> None:
    samples = np.zeros(10 * SAMPLE_RATE, dtype=np.int16)
    assert plan_chunks(samples, chunk_seconds=60) == [(0, len(samples))]


def test_plan_chunks_cuts_at_the_quiet_moment_and_covers_everything() -> None:
    # 100 s of loud audio with a 1 s silence at 52 s, inside the final 20 s of
    # a 60 s window.
    samples = np.full(100 * SAMPLE_RATE, 8000, dtype=np.int16)
    samples[52 * SAMPLE_RATE : 53 * SAMPLE_RATE] = 0

    windows = plan_chunks(samples, chunk_seconds=60, snap_seconds=20)

    assert len(windows) == 2
    cut = windows[0][1]
    assert 52 * SAMPLE_RATE <= cut <= 53 * SAMPLE_RATE
    assert windows[0][0] == 0
    assert windows[1] == (cut, len(samples))


async def test_asr_returns_srt_with_timestamps(client: TestClient) -> None:
    resp = await client.post(
        "/asr",
        params={
            "task": "transcribe",
            "language": "en",
            "output": "srt",
            "encode": "false",
        },
        data=form(pcm(5)),
    )

    assert resp.status == 200
    assert await resp.text() == (
        "1\n00:00:00,500 --> 00:00:02,000\nHello there.\n\n"
        "2\n00:00:02,500 --> 00:00:04,250\nGeneral Kenobi.\n"
    )
    call = client.fake.calls[0]  # type: ignore[attr-defined]
    assert call["samples"] == 5 * SAMPLE_RATE
    assert call["language"] == "en"
    assert call["task"] == "transcribe"


async def test_asr_offsets_cues_by_window(client: TestClient) -> None:
    # 10 s of loud audio with 0.5 s of silence at 7 s. A 8 s window snaps to it,
    # so there are two windows: [0, ~7.25 s) and [~7.25 s, 10 s).
    audio = np.full(10 * SAMPLE_RATE, 8000, dtype=np.int16)
    audio[7 * SAMPLE_RATE : int(7.5 * SAMPLE_RATE)] = 0
    client.server.app["chunk_seconds"] = 8  # type: ignore[union-attr]

    resp = await client.post(
        "/asr", params={"encode": "false"}, data=form(audio.tobytes())
    )

    srt = await resp.text()
    calls = client.fake.calls  # type: ignore[attr-defined]
    assert len(calls) == 2
    # Nothing is lost or repeated between windows.
    assert calls[0]["samples"] + calls[1]["samples"] == len(audio)
    # The second window's cues sit after the first window's cut: 7.25 s + 0.5 s.
    cut = calls[0]["samples"] / SAMPLE_RATE
    assert 7.0 <= cut <= 7.5
    assert f"{format_timestamp(cut + 0.5)} --> {format_timestamp(cut + 2.0)}" in srt
    assert srt.count("-->") == 4


async def test_asr_pins_the_language_found_in_the_first_window(
    client: TestClient,
) -> None:
    audio = np.full(10 * SAMPLE_RATE, 8000, dtype=np.int16)
    audio[7 * SAMPLE_RATE : int(7.5 * SAMPLE_RATE)] = 0
    client.server.app["chunk_seconds"] = 8  # type: ignore[union-attr]
    await client.post("/asr", params={"encode": "false"}, data=form(audio.tobytes()))

    languages = [c["language"] for c in client.fake.calls]  # type: ignore[attr-defined]
    assert languages == [None, "en"]


async def test_asr_txt_output(client: TestClient) -> None:
    resp = await client.post(
        "/asr", params={"output": "txt", "encode": "false"}, data=form(pcm(2))
    )
    assert await resp.text() == "Hello there.\nGeneral Kenobi."


@pytest.mark.parametrize(
    "params",
    [{"task": "dance"}, {"output": "vtt"}],
)
async def test_asr_rejects_bad_parameters(client: TestClient, params: dict) -> None:
    resp = await client.post(
        "/asr", params={"encode": "false", **params}, data=form(pcm(1))
    )
    assert resp.status == 400


async def test_asr_requires_the_audio_file_field(client: TestClient) -> None:
    resp = await client.post(
        "/asr", params={"encode": "false"}, data=form(pcm(1), "other")
    )
    assert resp.status == 400


async def test_asr_rejects_a_body_that_is_not_multipart(client: TestClient) -> None:
    resp = await client.post("/asr", params={"encode": "false"}, data=pcm(1))
    assert resp.status == 400


async def test_asr_rejects_empty_audio(client: TestClient) -> None:
    resp = await client.post("/asr", params={"encode": "false"}, data=form(b""))
    assert resp.status == 400


async def test_detect_language_matches_what_bazarr_reads(client: TestClient) -> None:
    resp = await client.post(
        "/detect-language", params={"encode": "false"}, data=form(pcm(3))
    )

    assert resp.status == 200
    assert await resp.json() == {
        "detected_language": "english",
        "language_code": "en",
        "confidence": 0.97,
    }


async def test_detect_language_only_listens_to_the_start(client: TestClient) -> None:
    long_audio = pcm(http_api.DETECT_SECONDS + 120)
    await client.post(
        "/detect-language", params={"encode": "false"}, data=form(long_audio)
    )

    seen = client.fake.calls[0]["detect_samples"]  # type: ignore[attr-defined]
    assert seen == http_api.DETECT_SECONDS * SAMPLE_RATE


async def test_detect_language_with_no_speech_reports_und(client: TestClient) -> None:
    client.fake.detected = (None, 0.0)  # type: ignore[attr-defined]
    resp = await client.post(
        "/detect-language", params={"encode": "false"}, data=form(pcm(3))
    )

    body = await resp.json()
    # Bazarr treats "und" as "no language" and moves on.
    assert body["language_code"] == "und"


async def test_non_faster_whisper_backend_is_501() -> None:
    app = build_app(FakeLoader(object()))  # type: ignore[arg-type]
    async with TestClient(TestServer(app)) as http:
        resp = await http.post("/asr", params={"encode": "false"}, data=form(pcm(1)))
        assert resp.status == 501


async def test_upload_is_deleted_after_the_request(
    client: TestClient, tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    await client.post("/asr", params={"encode": "false"}, data=form(pcm(1)))
    assert list(tmp_path.iterdir()) == []


def test_every_whisper_language_has_a_name() -> None:
    from wyoming_faster_whisper.languages import WHISPER_LANGUAGES

    missing = set(WHISPER_LANGUAGES) - set(http_api.LANGUAGE_NAMES)
    assert not missing, f"add names for {sorted(missing)}"
