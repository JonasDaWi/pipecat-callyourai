# pipecat-callyourai

Give your Pipecat voice bot a face. The avatar speaks with the bot's voice, lips in sync, and its video goes
out through whatever transport the bot uses (Daily, SmallWebRTC, LiveKit, ...).

```bash
pip install pipecat-callyourai
```

```python
from pipecat_callyourai import CallyouraiVideoService

avatar = CallyouraiVideoService(avatar_id="YOUR_AVATAR_ID")  # CALLYOURAI_API_KEY in the environment

pipeline = Pipeline(
    [
        transport.input(),
        stt,
        user_aggregator,
        llm,
        tts,
        avatar,  # after the TTS: takes the speech, gives back video + the same speech
        transport.output(),
        assistant_aggregator,
    ]
)
```

The transport must send video: `video_out_enabled=True, video_out_is_live=True, video_out_width=384,
video_out_height=384` (512 × 512 with `hd=True`, 684 × 384 with `background_url`). A complete bot is in
`examples/bot.py`.

No account yet? Three calls. The full guide for people and coding agents is at https://api.callyour.ai/llms.txt

```bash
API=https://api.callyour.ai
curl -X POST $API/v1/signup -d '{"email":"you@example.com"}' -H 'content-type: application/json'   # -> api_key
curl -X POST $API/v1/credits/checkout -H "authorization: Bearer $KEY" -H 'content-type: application/json' -d '{"amount":10}'   # euros
curl -X POST $API/v1/avatars -H "authorization: Bearer $KEY" -H 'content-type: application/json' \
     -d '{"name":"Me","image_url":"https://example.com/me.jpg"}'                                    # -> id
```

## How it works

The avatar is rendered on callyour.ai's servers. The service sends the bot's speech there and receives the
avatar's video and audio through a private room on callyour.ai's LiveKit server. You need no LiveKit account.
What the bot's TTS produced is replaced by the audio that comes back with the video, so both stay in sync.

- **Start:** the avatar needs a few seconds. What the bot says before that is held back and spoken by the
  avatar once it is there. If it does not arrive within `join_timeout` (60 s), the service pushes an error
  and the bot goes on with its own voice, without video.
- **Delay:** the avatar's speech comes back about two seconds after the bot's audio went in.
- **Interruptions:** on an `InterruptionFrame` the avatar stops talking and what was waiting is dropped.
- **Billing:** per second while the avatar's video is live; the session ends with the pipeline.

## Options

```python
CallyouraiVideoService(
    avatar_id="...",
    wait_seconds=120,  # every avatar busy: wait up to this long (max 120) instead of failing at once
    hd=True,  # Live HD: sharper video; it can take a minute or two to start, so set wait_seconds
    background_url="https://example.com/office.mp4",  # beta: looping video or image behind the avatar; not with hd
    max_minutes=30,
)
```

## Moods and gestures

```python
await avatar.set_mood("friendly")  # neutral, friendly, happy, laughing, thoughtful, empathetic, surprised, serious
await avatar.set_action("wave")  # wave, thumbs_up, explain_hands, look_side, tilt_smile, laugh, surprised, angry
```

A gesture shows about three seconds after the call. How clearly it comes out depends on the photo.
