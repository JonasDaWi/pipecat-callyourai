"""Give a Pipecat voice bot a face.

    avatar = CallyouraiVideoService(avatar_id="...")        # CALLYOURAI_API_KEY in the environment
    pipeline = Pipeline([transport.input(), stt, llm, tts, avatar, transport.output()])

The service goes after the TTS (or a speech-to-speech model). It takes the bot's speech out of the pipeline,
sends it to the avatar, and pushes what comes back: the avatar's video and the same speech, in sync with the
lips. It works with any transport that can send video (Daily, SmallWebRTC, LiveKit, ...).

The avatar is rendered on callyour.ai's servers. Speech and video travel through a private room on
callyour.ai's LiveKit server; the bot needs no LiveKit account for that.

The avatar needs a few seconds to start. What the bot says before that is held back and spoken by the avatar
as soon as it is there. If the avatar does not come (``join_timeout``), the service reports an error and the
bot goes on with its own voice, without video.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import time

import httpx
from livekit import rtc
from loguru import logger
from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InterruptionFrame,
    OutputImageRawFrame,
    SpeechOutputAudioRawFrame,
    StartFrame,
    TTSAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.ai_service import AIService
from pipecat.services.settings import ServiceSettings

DEFAULT_API_URL = "https://api.callyour.ai"
# The LiveKit Agents protocol between a voice agent and an avatar: speech as a byte stream of 16-bit PCM
# (closing the stream ends the utterance), and two remote calls.
AUDIO_TOPIC = "lk.audio_stream"
RPC_CLEAR_BUFFER = "lk.clear_buffer"
RPC_PLAYBACK_FINISHED = "lk.playback_finished"
SAMPLE_RATE = 16000
# The avatar's audio is pushed at this rate; the output transport resamples to its own.
OUT_RATE = 24000
# No speech for this long ends the utterance.
UTTERANCE_GAP_SECONDS = 0.5
# After an interruption, the avatar's audio is dropped until it confirms that it stopped, at most this long.
INTERRUPT_MUTE_SECONDS = 1.0
MOOD_ATTRIBUTE = "callyourai.mood"
# "<name>:<counter>": the counter makes a repeated gesture a change.
ACTION_ATTRIBUTE = "callyourai.action"
ACTIONS = ("wave", "thumbs_up", "explain_hands", "look_side", "tilt_smile", "laugh", "surprised", "angry")


class CallyouraiError(Exception):
    """The API refused a request. ``code`` is e.g. ``insufficient_credits`` or ``no_capacity``."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(f"{message} ({code}, HTTP {status})")
        self.status, self.code, self.message = status, code, message


class CallyouraiVideoService(AIService):
    def __init__(
        self,
        *,
        avatar_id: str,
        api_key: str | None = None,
        api_url: str | None = None,
        max_minutes: float | None = None,
        wait_seconds: int = 0,
        hd: bool = False,
        background_url: str | None = None,
        join_timeout: float = 60.0,
        **kwargs,
    ) -> None:
        """
        Args:
            avatar_id: The avatar to show (``POST /v1/avatars``, or the dashboard).
            api_key: Defaults to ``CALLYOURAI_API_KEY``.
            api_url: Defaults to ``CALLYOURAI_API_URL`` or https://api.callyour.ai.
            max_minutes: End the avatar session after this long.
            wait_seconds: When every avatar is busy, wait up to this long (at most 120) for a free one
                instead of failing at once.
            hd: Live HD: sharper video. It can take longer to start.
            background_url: Beta: a looping video or an image shown behind the avatar. Not with ``hd``.
            join_timeout: How long to wait for the avatar's video (on top of ``wait_seconds``) before the
                bot goes on with its own voice.
        """
        super().__init__(settings=ServiceSettings(model=None), **kwargs)
        self._api_key = api_key or os.environ.get("CALLYOURAI_API_KEY")
        if not self._api_key:
            raise ValueError("pass api_key or set CALLYOURAI_API_KEY")
        self._api_url = (api_url or os.environ.get("CALLYOURAI_API_URL") or DEFAULT_API_URL).rstrip("/")
        self._body: dict = {"avatar_id": avatar_id}
        for name, value in (("max_minutes", max_minutes), ("wait_seconds", max(0, min(int(wait_seconds), 120))),
                            ("hd", hd), ("background_url", background_url)):  # fmt: skip
            if value:
                self._body[name] = value
        self._join_timeout = join_timeout + self._body.get("wait_seconds", 0)
        self.session_id: str | None = None
        self._room: rtc.Room | None = None
        self._avatar = ""
        self._ready = asyncio.Event()
        # The bot speaks with its own voice: the avatar did not come.
        self._voice_only = False
        self._speech: asyncio.Queue[bytes] = asyncio.Queue()
        self._resampler = create_stream_resampler()
        self._send_task: asyncio.Task | None = None
        self._tasks: list[asyncio.Task] = []
        self._actions = 0
        # Speech went to the avatar that it has not reported as played ...
        self._playing = False
        # ... and after an interruption its audio is dropped until this time (see INTERRUPT_MUTE_SECONDS).
        self._muted_until = 0.0

    async def _call(self, method: str, path: str, body: dict | None = None) -> dict:
        async with httpx.AsyncClient(timeout=30) as http:
            response = await http.request(
                method, self._api_url + path, json=body, headers={"authorization": f"Bearer {self._api_key}"}
            )
        if response.status_code >= 400:
            try:
                error = response.json()["error"]
                raise CallyouraiError(response.status_code, error["code"], error["message"])
            except (ValueError, KeyError, TypeError):
                raise CallyouraiError(response.status_code, "http_error", response.text[:200]) from None
        return response.json()

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        try:
            answer = await self._call("POST", "/v1/sessions", self._body)
            self.session_id, self._avatar = answer["session_id"], answer["avatar_identity"]
            self._room = room = rtc.Room()
            room.on("track_subscribed", self._on_track)
            room.on("disconnected", lambda *_: self._ready.clear())
            await room.connect(answer["livekit_url"], answer["agent_token"])
            room.local_participant.register_rpc_method(RPC_PLAYBACK_FINISHED, self._on_playback_finished)
        except Exception as error:  # noqa: BLE001 - whatever fails, the bot can still talk
            self._voice_only = True
            await self.push_error(f"{self}: the avatar could not be started: {error}", exception=error)
            return
        self._send_task = self.create_task(self._send())
        self._tasks.append(self.create_task(self._give_up_waiting()))

    async def _give_up_waiting(self) -> None:
        try:
            await asyncio.wait_for(self._ready.wait(), self._join_timeout)
        except TimeoutError:
            self._voice_only = True
            await self.push_error(f"{self}: the avatar did not arrive within {self._join_timeout:.0f} s; "
                                  "the bot goes on with its own voice")  # fmt: skip
            # A session without video is not kept (or billed).
            await self._close()

    def _on_track(self, track: rtc.Track, _publication, participant: rtc.RemoteParticipant) -> None:
        if participant.identity != self._avatar:
            return
        if track.kind == rtc.TrackKind.KIND_VIDEO:
            self._tasks.append(self.create_task(self._receive_video(track)))
            self._ready.set()
        else:
            self._tasks.append(self.create_task(self._receive_audio(track)))

    async def _receive_video(self, track: rtc.Track) -> None:
        stream = rtc.VideoStream(track, format=rtc.VideoBufferType.RGB24)
        try:
            async for event in stream:
                image = event.frame
                await self.push_frame(
                    OutputImageRawFrame(image=bytes(image.data), size=(image.width, image.height), format="RGB")
                )
        finally:
            await stream.aclose()

    async def _receive_audio(self, track: rtc.Track) -> None:
        stream = rtc.AudioStream(track, sample_rate=OUT_RATE, num_channels=1)
        try:
            async for event in stream:
                if time.monotonic() >= self._muted_until:
                    await self.push_frame(
                        SpeechOutputAudioRawFrame(audio=bytes(event.frame.data), sample_rate=OUT_RATE, num_channels=1)
                    )
        finally:
            await stream.aclose()

    def _on_playback_finished(self, _data: rtc.RpcInvocationData) -> str:
        self._playing = False
        self._muted_until = 0.0
        return "ok"

    async def _send(self) -> None:
        """Send the bot's speech to the avatar, one byte stream per utterance."""
        assert self._room is not None
        await self._ready.wait()
        writer: rtc.ByteStreamWriter | None = None
        try:
            while True:
                try:
                    audio = await asyncio.wait_for(self._speech.get(), UTTERANCE_GAP_SECONDS if writer else None)
                except TimeoutError:
                    await writer.aclose()
                    writer = None
                    continue
                if writer is None:
                    writer = await self._room.local_participant.stream_bytes(
                        name="speech", topic=AUDIO_TOPIC, destination_identities=[self._avatar],
                        attributes={"sample_rate": str(SAMPLE_RATE), "num_channels": "1"},
                    )  # fmt: skip
                self._playing = True
                await writer.write(audio)
        finally:
            if writer is not None:
                with contextlib.suppress(Exception):
                    await writer.aclose()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, (TTSAudioRawFrame, SpeechOutputAudioRawFrame)) and not self._voice_only:
            audio = frame.audio
            if frame.num_channels > 1:  # the first channel
                audio = memoryview(audio).cast("h")[:: frame.num_channels].tobytes()
            self._speech.put_nowait(await self._resampler.resample(audio, frame.sample_rate, SAMPLE_RATE))
            return
        if isinstance(frame, InterruptionFrame):
            await self._interrupt()
        await self.push_frame(frame, direction)

    async def _interrupt(self) -> None:
        """Drop what is waiting to be said and make the avatar stop talking."""
        if self._send_task is None or self._voice_only:
            return
        await self.cancel_task(self._send_task)
        self._speech = asyncio.Queue()
        self._resampler = create_stream_resampler()
        self._send_task = self.create_task(self._send())
        if self._playing and self._room is not None:
            self._muted_until = time.monotonic() + INTERRUPT_MUTE_SECONDS
            try:
                await self._room.local_participant.perform_rpc(
                    destination_identity=self._avatar, method=RPC_CLEAR_BUFFER, payload="", response_timeout=2
                )
            except Exception as error:  # noqa: BLE001 - the avatar is gone or still joining
                logger.debug(f"{self}: the avatar did not take the interruption: {error}")
                self._playing = False

    async def set_mood(self, mood: str) -> None:
        """The face for what the bot says next: neutral, friendly, happy, laughing, thoughtful, empathetic,
        surprised or serious."""
        if self._room is not None:
            await self._room.local_participant.set_attributes({MOOD_ATTRIBUTE: mood})

    async def set_action(self, action: str) -> None:
        """Play a one-shot gesture, one of ``ACTIONS``. It shows about three seconds later."""
        if action not in ACTIONS:
            raise ValueError(f"unknown action {action!r}; one of: {', '.join(ACTIONS)}")
        if self._room is not None:
            self._actions += 1
            await self._room.local_participant.set_attributes({ACTION_ATTRIBUTE: f"{action}:{self._actions}"})

    async def stop(self, frame: EndFrame) -> None:
        await super().stop(frame)
        await self._close()

    async def cancel(self, frame: CancelFrame) -> None:
        await super().cancel(frame)
        await self._close()

    async def _close(self) -> None:
        """End the avatar session and leave the room."""
        current = asyncio.current_task()
        tasks, self._tasks, self._send_task = [*self._tasks, self._send_task], [], None
        for task in tasks:
            if task is not None and task is not current:
                await self.cancel_task(task)
        session_id, self.session_id = self.session_id, None
        if session_id is not None:
            try:
                await self._call("DELETE", f"/v1/sessions/{session_id}")
            except Exception as error:  # noqa: BLE001 - it also ends when the bot leaves the room
                logger.warning(f"{self}: could not end avatar session {session_id}: {error}")
        room, self._room = self._room, None
        if room is not None:
            await room.disconnect()
