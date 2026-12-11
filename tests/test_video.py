"""The service without a network: what it does with the bot's speech, and when the avatar cannot start."""

import pytest
from pipecat.frames.frames import ErrorFrame, InterruptionFrame, TextFrame, TTSAudioRawFrame
from pipecat.tests.utils import run_test

from pipecat_callyourai import CallyouraiError, CallyouraiVideoService, video

SPEECH = TTSAudioRawFrame(audio=b"\x01\x00" * 2400, sample_rate=24000, num_channels=1)  # 100 ms


class FakeRoom:
    """A room in which the avatar never shows up."""

    def __init__(self):
        self.local_participant = self
        self.handlers, self.left = {}, False

    def on(self, event, handler):
        self.handlers[event] = handler

    async def connect(self, url, token):
        self.joined = (url, token)

    def register_rpc_method(self, name, handler):
        self.handlers[name] = handler

    async def disconnect(self):
        self.left = True


def service(monkeypatch, answer):
    calls = []

    async def call(self, method, path, body=None):
        calls.append((method, path, body))
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(CallyouraiVideoService, "_call", call)
    monkeypatch.setattr(video.rtc, "Room", FakeRoom)
    return CallyouraiVideoService(avatar_id="a1", api_key="k", wait_seconds=500, hd=True), calls


STARTED = {"session_id": "s1", "avatar_identity": "callyourai-avatar", "livekit_url": "wss://x", "agent_token": "t"}


async def test_speech_is_taken_out_of_the_pipeline_and_held_for_the_avatar(monkeypatch):
    avatar, calls = service(monkeypatch, STARTED)
    await run_test(avatar, frames_to_send=[SPEECH, TextFrame("hi"), SPEECH], expected_down_frames=[TextFrame])
    assert calls[0] == ("POST", "/v1/sessions", {"avatar_id": "a1", "wait_seconds": 120, "hd": True})
    # Ending the pipeline ends the session and leaves the room.
    assert calls[-1] == ("DELETE", "/v1/sessions/s1", None) and avatar.session_id is None


async def test_speech_reaches_the_avatar_as_16_khz_audio(monkeypatch):
    avatar, _ = service(monkeypatch, STARTED)
    held = []
    put = avatar._speech.put_nowait
    monkeypatch.setattr(avatar._speech, "put_nowait", lambda audio: (held.append(audio), put(audio)))
    await run_test(avatar, frames_to_send=[SPEECH, SPEECH, SPEECH], expected_down_frames=[])
    assert 0 < sum(map(len, held)) <= 3 * 3200  # 100 ms at 16 kHz, 16 bit, each


async def test_an_interruption_drops_what_was_waiting(monkeypatch):
    avatar, _ = service(monkeypatch, STARTED)
    first = avatar._speech
    await run_test(
        avatar, frames_to_send=[SPEECH, InterruptionFrame(), SPEECH], expected_down_frames=[InterruptionFrame]
    )
    assert avatar._speech is not first


async def test_without_an_avatar_the_bot_keeps_its_own_voice(monkeypatch):
    avatar, _ = service(monkeypatch, CallyouraiError(402, "insufficient_credits", "Buy credits first."))
    _, up = await run_test(avatar, frames_to_send=[SPEECH], expected_down_frames=[TTSAudioRawFrame],
                              expected_up_frames=[ErrorFrame])  # fmt: skip
    assert "insufficient_credits" in up[0].error


def test_an_api_key_is_required(monkeypatch):
    monkeypatch.delenv("CALLYOURAI_API_KEY", raising=False)
    with pytest.raises(ValueError):
        CallyouraiVideoService(avatar_id="a1")
