# Integrating an external agent with the live avatar

This guide is for connecting an agent that **already has its own STT and TTS**
(and does not need this project's STT/LLM/TTS at all) to the live avatar
renderer. Use the `external_agent` conversation engine: your agent sends its
already-synthesized speech audio to the avatar server, and receives back a
lip-synced video (+ that same audio, played back in sync) over WebRTC.

If your agent needs *this* system to do STT/LLM/TTS for it, this is the
wrong engine — see the `pipeline` engine instead (decoupled STT/LLM/TTS,
`conversation_engines/pipeline_client.py`).

## Architecture

Two separate connections, deliberately not one:

1. **Audio in — a WebSocket you open to the avatar server** (`/agent/audio`).
   You send your TTS audio here as it's produced, plus small JSON control
   messages marking turn boundaries. This is a plain, authenticated
   WebSocket — not WebRTC — because it carries audio at whatever pace your
   agent produces it, not real-time-paced RTP.
2. **Video out — a standard WebRTC connection you establish via `/offer`**.
   This is how you receive the rendered avatar (video + its voice, which is
   the same audio you sent, played back in sync with the lip movement).

Why two connections instead of one: WebRTC's audio transport (RTP) is tuned
for live capture arriving at roughly real-time speed. Your TTS audio might
arrive in bursts faster or slower than that. A WebSocket has no such
assumption; you send bytes whenever they're ready and the server paces
playback itself. This also matches how this project's other engines work
internally (they too speak WebSocket to their audio backend, and only the
browser/viewer leg is WebRTC).

```
Your agent                         Avatar server
-----------                        --------------
1. GET  /avatars            ---->  { avatars: [...], backgrounds: [...] }
2. GET  /ice-servers         ---->  { iceServers: [...], iceTransportPolicy }
3. Build a WebRTC offer
   (video: recvonly, audio: recvonly, no mic track)
4. POST /offer               ---->  { sdp, type }  (SDP answer)
   { engine: {type: "external_agent"}, sdp, type, avatar_id, background_id }
5. setRemoteDescription(answer)
   -> video + avatar-voice tracks start arriving
6. Connect WebSocket /agent/audio
   Header: Authorization: Bearer <AGENT_API_TOKEN>
7. Send {"type": "session_start", "sample_rate": 24000, "format": "pcm16"}   (optional)
8. For each utterance you speak:
     Send {"type": "turn_start"}
     Send binary audio frames as you synthesize them
       (PCM16LE mono, or a continuous MP3 byte stream if format is "mp3")
     Send {"type": "turn_end"}
9. To interrupt playback immediately (barge-in): {"type": "interrupt"}
```

## Step 1 — discover an avatar/background

```
GET /avatars
-> {"avatars": ["<id>", ...], "backgrounds": ["<id>", ...]}
```

Pick one id from each list; both are required on `/offer`.

## Step 2 — get ICE server config

```
GET /ice-servers
-> {"iceServers": [...], "iceTransportPolicy": "all"}
```

Use these when constructing your `RTCPeerConnection`. On a simple LAN/local
setup this may just be a default STUN server with no TURN — pass it through
either way for portability.

## Step 3 — build the WebRTC offer (video/audio receive-only)

Your side does **not** send a microphone track — you have no mic input to
give this connection; your audio goes over the separate WebSocket in step 6.
Add two receive-only transceivers, nothing else:

- `audio`, direction `recvonly` — carries the avatar's voice (the same PCM
  you send it, played back in sync with the video)
- `video`, direction `recvonly` — carries the rendered avatar frames

This project's signaling does **not** support trickle ICE — there is no
endpoint for exchanging candidates after the initial offer/answer. Gather
all ICE candidates before sending the offer (wait for
`iceGatheringState === "complete"`, or the aiortc equivalent).

## Step 4 — POST /offer

```
POST /offer
Content-Type: application/json

{
  "engine": {"type": "external_agent"},
  "sdp": "<your offer SDP>",
  "type": "offer",
  "avatar_id": "<from step 1>",
  "background_id": "<from step 1>"
}
```

Response: `{"sdp": "<answer SDP>", "type": "answer"}`. Apply it with
`setRemoteDescription`.

Failure modes:
- `400` — bad avatar/background id, or the server has no `AGENT_API_TOKEN`
  configured (the `external_agent` engine is disabled entirely until it is).
- `409` — another session is already active. This demo server handles one
  session at a time; wait and retry, or ensure nothing else is using it.

Once connected, your `RTCPeerConnection`'s `ontrack` handler receives the
video track and the avatar's voice audio track — render/play these however
your stack normally consumes WebRTC media.

## Step 5 — connect the audio WebSocket

```
WebSocket: ws://<host>/agent/audio   (wss:// if the server is behind TLS)
Header:    Authorization: Bearer <AGENT_API_TOKEN>
```

Connect this **after** `/offer` has succeeded — the server only accepts an
`/agent/audio` connection while an `external_agent` session is active.

Auth is checked before the WebSocket handshake completes. An invalid/missing
token, or no active `external_agent` session to attach to, both surface to
your client as a rejected handshake (HTTP 403) — the server log distinguishes
the two reasons, but the wire-level rejection looks the same either way, so
don't try to branch client-side logic on *why* it was rejected; just treat
403 as "check your token and make sure `/offer` succeeded first."

## Step 6 — the message protocol

Two frame types on the same socket:

**JSON text frames** — control messages:

| Message | Meaning |
|---|---|
| `{"type": "session_start", "sample_rate": 24000, "format": "pcm16"}` | Optional, send once, right after connecting. `sample_rate` and `format` both have defaults (see below) — omit either field, or the whole message, to accept them. |
| `{"type": "turn_start"}` | Begin a new utterance. Opens a new avatar-speech segment. |
| `{"type": "turn_end"}` | End the current utterance. Closes the segment. |
| `{"type": "interrupt"}` | Barge-in: immediately stop and discard whatever the avatar is currently playing (closes any open segment first, then clears playback). Send this the moment your own system detects the user interrupting. |

**Binary frames** — audio, in whichever format you declared in `session_start`:

- **`format: "pcm16"` (the default)** — 16-bit signed PCM, **little-endian**,
  **mono**, no container/header (just raw samples) at the `sample_rate` you
  declared. Any sample rate works (the server resamples internally);
  matching the server's native 24000 Hz avoids that resampling step.
- **`format: "mp3"`** — send a continuous MP3 byte stream for the turn (the
  same shape OmniVoiceTTS's own `/tts/stream-chunks` endpoint produces:
  encoder frames written progressively, not one MP3 file per WebSocket
  message). Decoded server-side as it arrives, so you don't need to buffer
  a whole utterance before sending. `sample_rate` from `session_start` is
  ignored for this format — MP3 is self-describing.
- Send only between a `turn_start` and the matching `turn_end`. Audio sent
  outside an open turn is silently dropped (and logged server-side) — always
  wrap your audio in `turn_start`/`turn_end`.
- Chunk size (how much audio per WebSocket binary message) is up to you either
  way; there's no framing/length-prefix needed since each WebSocket message is
  already a discrete frame. Smaller chunks (tens of milliseconds of audio, or
  just "whatever your encoder flushes at a time" for MP3) give lower
  end-to-end latency than one giant per-turn blob, since the server starts
  rendering/playing back as chunks arrive rather than waiting for the whole
  utterance.

Sending a second `turn_start` without a `turn_end` in between auto-closes the
previous turn first (a safety net) — but don't rely on this; always send
`turn_end` when you're done speaking. For an MP3 turn, `turn_end`/`interrupt`
also flushes the decoder before the segment is considered closed, so audio
already sent is never lost even if you end the turn immediately after your
last write.

## Reconnecting

If your WebSocket drops, just reconnect and repeat step 5 — the underlying
avatar session (from `/offer`) keeps running independently and a fresh
connection is accepted, replacing any stale one. If the *whole* session ends
(idle timeout, or you close the WebRTC connection), you need to redo the
whole flow starting at `/offer`, since a new session means a new engine
instance.

## Reference implementation sketch (Python)

Any language with a WebSocket client and a WebRTC library works — the wire
protocol above is the actual contract. This sketch uses `websockets` for the
audio channel and `aiortc` for WebRTC, since both are already proven
server-side in this project.

```python
import asyncio, json, httpx
from aiortc import RTCPeerConnection, RTCSessionDescription, RTCConfiguration, RTCIceServer
import websockets

BASE_URL = "http://avatar-host:7860"
AGENT_TOKEN = "..."  # matches the server's AGENT_API_TOKEN

async def main():
    async with httpx.AsyncClient(base_url=BASE_URL) as http:
        avatars = (await http.get("/avatars")).json()
        avatar_id = avatars["avatars"][0]
        background_id = avatars["backgrounds"][0]

        ice = (await http.get("/ice-servers")).json()
        servers = [RTCIceServer(**s) for s in ice["iceServers"]]

        pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=servers))

        @pc.on("track")
        def on_track(track):
            ...  # consume track.recv() frames (video or the avatar's voice)

        pc.addTransceiver("audio", direction="recvonly")
        pc.addTransceiver("video", direction="recvonly")

        offer = await pc.createOffer()
        await pc.setLocalDescription(offer)
        while pc.iceGatheringState != "complete":
            await asyncio.sleep(0.05)

        r = await http.post("/offer", json={
            "engine": {"type": "external_agent"},
            "sdp": pc.localDescription.sdp,
            "type": pc.localDescription.type,
            "avatar_id": avatar_id,
            "background_id": background_id,
        })
        r.raise_for_status()
        answer = r.json()
        await pc.setRemoteDescription(RTCSessionDescription(**answer))

    ws_url = BASE_URL.replace("http://", "ws://").replace("https://", "wss://") + "/agent/audio"
    async with websockets.connect(
        ws_url, additional_headers={"Authorization": f"Bearer {AGENT_TOKEN}"}
    ) as ws:
        await ws.send(json.dumps({"type": "session_start", "sample_rate": 24000}))

        # For each utterance your agent's TTS produces:
        await ws.send(json.dumps({"type": "turn_start"}))
        async for pcm_chunk in your_tts_stream():  # bytes: int16 mono @ 24000Hz
            await ws.send(pcm_chunk)
        await ws.send(json.dumps({"type": "turn_end"}))

        # If the user interrupts:
        # await ws.send(json.dumps({"type": "interrupt"}))

asyncio.run(main())
```

To send MP3 instead of raw PCM, change the `session_start` message to
`{"type": "session_start", "format": "mp3"}` and write your encoder's output
bytes to the WebSocket in place of `pcm_chunk` above — no other change needed.

## Server-side setup checklist

- `AGENT_API_TOKEN` must be set in the avatar server's `.env` (or process
  env) — without it, `/agent/audio` rejects every connection and `/offer`
  refuses to start an `external_agent` session at all.
- The avatar server currently handles **one session at a time**. If you need
  concurrent sessions, that's a server-side change, not something to work
  around on the client.
- `/offer` itself is not authenticated (a pre-existing gap in this demo
  server, unrelated to the `external_agent` engine specifically) — worth
  addressing if this is exposed beyond a trusted network.
