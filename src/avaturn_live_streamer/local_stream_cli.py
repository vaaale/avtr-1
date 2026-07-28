# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Local-dev CLI: serves a tiny FastAPI app on localhost that lets a browser
peer connect via WebRTC, configure a conversation engine in the UI (OpenAI
Realtime / Cartesia, with credentials kept in the browser's localStorage), and
runs the same stream pipeline as `run-session` but with a `LocalRTC` peer
(aiortc-backed) in place of Daily.

No Daily API key or Daily SDK frontend required, and no OPENAI__API_KEY /
CARTESIA_* env vars: credentials are POSTed per-session and the server mints
short-lived tokens for each.

Sessions are one-at-a-time but reusable: disconnect and click Start again for
a new one.

Invoke via:
    uv run python -m avaturn_live_streamer.local_stream_cli [--host 0.0.0.0] [--port 7860]
"""

import asyncio
from enum import Enum
from pathlib import Path
from typing import Annotated, Literal

import httpx
import typer
import uvicorn
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile, WebSocket
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from avaturn_live_streamer.core.logs import get_logger, setup_logging
from avaturn_live_streamer.settings import get_config
from avaturn_live_streamer.types import BackgroundId, RendererAvatarId
from avaturn_live_streamer.clocks import StreamClocks
from avaturn_live_streamer.config import RendererConfig
from avaturn_live_streamer.conversation_engines.builders import (
    BuiltEngine,
    EngineOptions,
    build_engine,
)
from avaturn_live_streamer.conversation_engines.clients.tts_client import OmniVoiceTtsClient
from avaturn_live_streamer.conversation_engines.configs import ExternalAgentConversationEngineConfig
from avaturn_live_streamer.conversation_engines.external_agent_client import ExternalAgentClient
from avaturn_live_streamer.event_bus import EventBus
from avaturn_live_streamer.events import Shutdown
from avaturn_live_streamer.localrtc import (
    LocalRTC,
    LocalRTCWorklet,
    has_turn,
    resolve_ice_servers,
    serialize_ice_servers,
)


def _filter_sdp_to_relay_only(sdp: str) -> str:
    """Strip ``typ host`` and ``typ srflx`` candidate lines from an SDP answer.

    aiortc's ``RTCConfiguration`` in this version doesn't accept
    ``iceTransportPolicy``, so it always gathers all candidate types. When the
    server is on AWS behind an SG that blocks inbound UDP, the host/srflx
    candidates (private/docker IPs and the public IP) are useless to the
    browser; worse, Cloudflare TURN refuses ``CreatePermission`` for the RFC1918
    addresses and Firefox handles that by tearing down the whole TURN
    allocation -- killing the relay-relay pair too. By dropping the unusable
    candidates from the SDP we keep only the relay candidate, which the browser
    can reach via Cloudflare.
    """
    out: list[str] = []
    for line in sdp.splitlines():
        if line.startswith("a=candidate:") and (" typ host" in line or " typ srflx" in line):
            continue
        out.append(line)
    # Preserve trailing newline behavior of the original.
    return "\r\n".join(out) + ("\r\n" if sdp.endswith(("\n", "\r\n")) else "")
from avaturn_live_streamer.renderer import create_renderer_client_registry
from avaturn_live_streamer.runner import run_stream
from avaturn_live_streamer.types import PixelFormat
from avaturn_live_streamer.worklets.delayed_event import run_delayed_event_worklet
from avaturn_live_streamer.worklets.rendering import RenderingWorklet
from avaturn_live_streamer.worklets.timeout import TimeoutWorklet

_LOGGER = get_logger()

_UI_HTML_PATH = Path(__file__).parent / "local_stream_ui.html"
_INTEGRATION_GUIDE_PATH = (
    Path(__file__).parent.parent.parent / "docs" / "external-agent-integration.md"
)


class _LogLevel(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"


class _OfferBody(BaseModel):
    engine: EngineOptions
    sdp: str
    type: Literal["offer"]
    avatar_id: str
    background_id: str


_RENDERER_MODEL = "avtrn-1"


def _renderer_base_url() -> str | None:
    cfg = get_config()
    rc = cfg.renderers.renderers.get(_RENDERER_MODEL)
    if rc is None or not rc.lb_or_instance_url:
        return None
    # For `single` mode this is the renderer instance itself; for `load-balanced`
    # mode it's the LB. Both serve /avatars from the renderer registry.
    return rc.lb_or_instance_url.rstrip("/")


class _SessionSlot:
    """One concurrent session at a time. Slot is released when the session task ends."""

    def __init__(self) -> None:
        self._task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()
        # Set by `/offer` when the session's engine is `external_agent`, read by
        # `/agent/audio` to hand off the connection. Cleared alongside `_task`
        # so a stale reference can't outlive its session.
        self.external_agent: ExternalAgentClient | None = None

    async def claim(self) -> None:
        async with self._lock:
            if self._task is not None and not self._task.done():
                raise HTTPException(status_code=409, detail="Another session is active")
            self._task = None

    def attach(self, task: asyncio.Task[None]) -> None:
        self._task = task
        task.add_done_callback(self._on_done)

    def _on_done(self, task: asyncio.Task[None]) -> None:
        if task is self._task:
            self._task = None
            self.external_agent = None
        if task.cancelled():
            _LOGGER.info("local-stream session cancelled; slot free")
            return
        if (exc := task.exception()) is not None:
            _LOGGER.error("local-stream session failed; slot free", error=str(exc), exc_info=exc)
            return
        _LOGGER.info("local-stream session ended; slot free")


async def _run_session(
    *,
    built_engine: BuiltEngine,
    peer: LocalRTC,
    avatar: str,
    background: str,
    idle_timeout: int,
    max_duration: int,
) -> None:
    cfg = get_config()
    renderer_registry = create_renderer_client_registry(cfg.renderers)
    # Build the renderer config directly — the session/avatar DB is not vendored
    # for the localrtc-only slice; `avatar` here is the renderer-side avatar id.
    renderer_config = RendererConfig(
        avatar_id=RendererAvatarId(avatar),
        background_id=BackgroundId(background),
        pixel_format=PixelFormat.YUV_I420,
        model="avtrn-1",
    )
    _engine_config, engine_run = built_engine
    pixel_format = renderer_config.pixel_format

    rendering = RenderingWorklet(renderer_registry, renderer_config)
    peer_worklet = LocalRTCWorklet(peer, pixel_format)
    timeout_worklet = TimeoutWorklet(idle_timeout, max_duration)

    needs_stop = asyncio.Event()

    async def _emit_stop(bus: EventBus, _clock: StreamClocks):
        _ = _clock

        async def _set_stop():
            async with bus.subscribe(Shutdown) as sub:
                bus.ready()
                await sub.get_next()
                needs_stop.set()

        asyncio.create_task(_set_stop())
        await needs_stop.wait()
        await bus.publish(Shutdown())

    try:
        await run_stream(
            rendering.run,
            peer_worklet.run,
            run_delayed_event_worklet,
            engine_run,
            timeout_worklet.run,
            _emit_stop,
        )
    finally:
        await peer.close()


def _make_app(
    *,
    idle_timeout: int,
    max_duration: int,
) -> FastAPI:
    app = FastAPI()
    slot = _SessionSlot()

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return _UI_HTML_PATH.read_text()

    @app.get("/avatars")
    async def avatars_route() -> dict[str, object]:
        """Proxy of the renderer's ``/avatars`` endpoint.

        The renderer auto-discovers loaded avatars and backgrounds at startup;
        we surface both lists to the browser so the user can pick known-good
        ids. The browser UI is solely responsible for what's selected per
        session.
        """
        base = _renderer_base_url()
        result: dict[str, object] = {"avatars": [], "backgrounds": []}
        if not base:
            result["error"] = "renderer URL not configured"
            return result
        try:
            async with httpx.AsyncClient(timeout=5.0) as http:
                r = await http.get(f"{base}/avatars")
                r.raise_for_status()
                data = r.json()
        except Exception as exc:
            _LOGGER.warning("renderer /avatars proxy failed", error=str(exc))
            result["error"] = f"renderer /avatars failed: {exc}"
            return result
        if isinstance(data, dict):
            avatars_list = data.get("avatars")
            if isinstance(avatars_list, list):
                result["avatars"] = [str(a) for a in avatars_list]
            backgrounds_list = data.get("backgrounds")
            if isinstance(backgrounds_list, list):
                result["backgrounds"] = [str(b) for b in backgrounds_list]
        return result

    @app.get("/pipeline/defaults")
    async def pipeline_defaults() -> dict[str, str]:
        """Non-secret default endpoints for the pipeline engine's UI fields."""
        cfg = get_config()
        return {
            "stt_base_url": cfg.pipeline_stt_base_url,
            "llm_base_url": cfg.pipeline_llm_base_url,
            "tts_base_url": cfg.pipeline_tts_base_url,
        }

    @app.get("/pipeline/tts/voices")
    async def pipeline_tts_voices(base_url: str, api_key: str | None = None) -> dict[str, object]:
        """Proxy of the OmniVoiceTTS `/tts/voices` endpoint.

        Proxied (rather than called directly from the browser) so the
        pipeline engine's own TTS client stays the single place that knows
        the OmniVoiceTTS API shape.
        """
        client = OmniVoiceTtsClient(base_url=base_url, api_key=api_key)
        try:
            voices = await client.list_voices()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"tts voices failed: {exc}") from exc
        finally:
            await client.aclose()
        return {"voices": [v.model_dump() for v in voices]}

    @app.get("/pipeline/tts/voice-design-options")
    async def pipeline_tts_voice_design_options(
        base_url: str, api_key: str | None = None
    ) -> dict[str, object]:
        client = OmniVoiceTtsClient(base_url=base_url, api_key=api_key)
        try:
            options = await client.voice_design_options()
        except Exception as exc:
            raise HTTPException(
                status_code=502, detail=f"tts voice-design options failed: {exc}"
            ) from exc
        finally:
            await client.aclose()
        return options.model_dump()

    @app.post("/pipeline/tts/upload-reference")
    async def pipeline_tts_upload_reference(
        base_url: Annotated[str, Form()],
        file: Annotated[UploadFile, File()],
        api_key: Annotated[str | None, Form()] = None,
    ) -> dict[str, str]:
        """Upload a voice-clone reference sample, returning its server-side
        path for use as `ref_audio` on subsequent TTS calls.

        OmniVoiceTTS only accepts `ref_audio` as a path already inside its
        safe-root allowlist, so cloning is always this upload-then-refer
        two-step (see `OmniVoiceTtsClient.upload_reference_audio`).
        """
        client = OmniVoiceTtsClient(base_url=base_url, api_key=api_key)
        try:
            data = await file.read()
            path = await client.upload_reference_audio(
                file.filename or "reference.wav",
                data,
                file.content_type or "application/octet-stream",
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"tts upload failed: {exc}") from exc
        finally:
            await client.aclose()
        return {"path": path}

    @app.get("/pipeline/stt/models")
    async def pipeline_stt_models(base_url: str, api_key: str | None = None) -> dict[str, object]:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        try:
            async with httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=10.0) as http:
                r = await http.get("/v1/models", headers=headers)
                r.raise_for_status()
                data = r.json()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"stt models failed: {exc}") from exc
        models = [str(m["id"]) for m in data.get("data", []) if m.get("id")]
        return {"models": models}

    @app.get("/ice-servers")
    async def ice_servers_route() -> dict[str, object]:
        servers = await resolve_ice_servers()
        # Keep iceTransportPolicy as "all" even when TURN is configured. The
        # probe established that the working pair is server-TURN-relay <->
        # browser-srflx (the browser's home public IP via STUN, reached because
        # the home router is cone NAT). Forcing relay drops srflx from the
        # browser's offer and -- combined with whatever Cloudflare TURN does
        # for relay-to-relay -- aioice never actually starts ICE checks. Letting
        # the browser advertise host + srflx + relay lets ICE pick the path
        # that's known to work.
        return {
            "iceServers": serialize_ice_servers(servers),
            "iceTransportPolicy": "all",
        }

    @app.post("/probe-offer")
    async def probe_offer(body: dict[str, str]) -> dict[str, str]:
        """ICE-only probe: negotiate a PC with policy=all and close it shortly.

        Used by the browser's connectivity check to discover whether the
        selected candidate pair is direct (host/srflx) or relayed (relay), i.e.
        whether the server is actually reachable on UDP from the browser.
        Does NOT touch the session slot or start any pipeline.
        """
        sdp = body.get("sdp")
        type_ = body.get("type")
        if not sdp or type_ != "offer":
            raise HTTPException(status_code=400, detail="missing sdp/type=offer")
        servers = await resolve_ice_servers()
        pc = RTCPeerConnection(
            configuration=RTCConfiguration(iceServers=servers),  # policy=all (default)
        )
        await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type=type_))
        answer = await pc.createAnswer()
        assert answer is not None
        await pc.setLocalDescription(answer)

        async def _close_later() -> None:
            await asyncio.sleep(15.0)
            try:
                await pc.close()
            except Exception:
                pass

        asyncio.create_task(_close_later())
        local = pc.localDescription
        sdp_out = local.sdp
        if has_turn(servers):
            sdp_out = _filter_sdp_to_relay_only(sdp_out)
        return {"sdp": sdp_out, "type": local.type}

    @app.get("/agent/docs")
    async def agent_docs() -> Response:
        """Public, unauthenticated copy of the `external_agent` integration guide
        (`docs/external-agent-integration.md`) -- meant to be handed to (or
        fetched by) whatever builds the other side of `/agent/audio`. No
        `AGENT_API_TOKEN` needed to read this; it's documentation, not the
        endpoint it describes.
        """
        if not _INTEGRATION_GUIDE_PATH.exists():
            raise HTTPException(status_code=404, detail="integration guide not found")
        return Response(content=_INTEGRATION_GUIDE_PATH.read_text(), media_type="text/markdown")

    @app.websocket("/agent/audio")
    async def agent_audio(websocket: WebSocket) -> None:
        """Attach point for the `external_agent` engine (see
        `conversation_engines/external_agent_client.py` for the wire protocol).

        Auth is checked *before* accepting the connection (an invalid/missing
        bearer token results in a rejected handshake, not an accepted socket
        that's then closed) and requires `AGENT_API_TOKEN` to be configured --
        with it unset, every connection is rejected, disabling this endpoint.
        """
        expected_token = get_config().agent_api_token
        auth_header = websocket.headers.get("authorization", "")
        presented_token = (
            auth_header[len("Bearer ") :].strip()
            if auth_header.lower().startswith("bearer ")
            else ""
        )
        if not expected_token or presented_token != expected_token:
            _LOGGER.warning("agent/audio: rejected (missing/invalid bearer token)")
            await websocket.close(code=4401)
            return

        engine = slot.external_agent
        if engine is None:
            _LOGGER.warning("agent/audio: rejected (no active external_agent session)")
            await websocket.close(code=4404)
            return

        await websocket.accept()
        await engine.attach_websocket(websocket)

    @app.post("/offer")
    async def offer(body: _OfferBody) -> dict[str, str]:
        await slot.claim()

        # Build the conversation engine up front (mints any tokens) so credential
        # / network errors surface as HTTP 4xx/5xx here instead of disappearing
        # into the fire-and-forget session task.
        try:
            built_engine = await build_engine(body.engine, stream_id="local")
        except HTTPException:
            raise
        except Exception as exc:
            _LOGGER.warning("engine build failed", error=str(exc))
            raise HTTPException(status_code=400, detail=f"engine build failed: {exc}") from exc

        engine_config, engine_run = built_engine
        if isinstance(engine_config, ExternalAgentConversationEngineConfig):
            if not get_config().agent_api_token:
                raise HTTPException(
                    status_code=400,
                    detail="external_agent engine requires AGENT_API_TOKEN to be set",
                )
            # `engine_run` is `ExternalAgentClient(...).run` bound to the instance
            # `/agent/audio` needs a handle to, to hand off the WebSocket connection.
            slot.external_agent = engine_run.__self__  # type: ignore[attr-defined]

        ice_servers = await resolve_ice_servers()
        pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=ice_servers))
        peer = LocalRTC(pc)

        # Diagnostic: log the candidate types the browser actually sent us. If
        # the offer doesn't include relay candidates, the wait-for-gathering
        # change on the JS side didn't take effect.
        remote_candidate_lines = [
            line for line in body.sdp.splitlines() if line.startswith("a=candidate:")
        ]
        _LOGGER.info(
            "/offer remote candidates",
            count=len(remote_candidate_lines),
            candidates=remote_candidate_lines,
        )

        await pc.setRemoteDescription(RTCSessionDescription(sdp=body.sdp, type=body.type))
        answer = await pc.createAnswer()
        assert answer is not None
        await pc.setLocalDescription(answer)

        # Diagnostic: log the candidates the server gathered. If our SDP filter
        # is overly aggressive (or aiortc didn't gather any relay), we'll see it.
        local_candidate_lines = [
            line for line in pc.localDescription.sdp.splitlines() if line.startswith("a=candidate:")
        ]
        _LOGGER.info(
            "/offer local candidates",
            count=len(local_candidate_lines),
            candidates=local_candidate_lines,
        )

        chosen_avatar = body.avatar_id.strip()
        if not chosen_avatar:
            raise HTTPException(status_code=400, detail="avatar_id is required")
        chosen_background = body.background_id.strip()
        if not chosen_background:
            raise HTTPException(status_code=400, detail="background_id is required")
        task = asyncio.create_task(
            _run_session(
                built_engine=built_engine,
                peer=peer,
                avatar=chosen_avatar,
                background=chosen_background,
                idle_timeout=idle_timeout,
                max_duration=max_duration,
            )
        )
        slot.attach(task)

        local = pc.localDescription
        sdp_out = local.sdp
        if has_turn(ice_servers):
            sdp_out = _filter_sdp_to_relay_only(sdp_out)
        return {"sdp": sdp_out, "type": local.type}

    return app


def run_local_stream(
    host: Annotated[
        str, typer.Option(help="Bind address (use 0.0.0.0 for remote/Docker)")
    ] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Local server port")] = 8081,
    idle_timeout: Annotated[int, typer.Option(help="Idle timeout (s)")] = 30,
    max_duration: Annotated[int, typer.Option(help="Max session duration (s)")] = 3600,
    log_level: Annotated[_LogLevel, typer.Option()] = _LogLevel.INFO,
) -> None:
    """Start a local WebRTC streaming session server (aiortc-backed).

    Opens a localhost UI; pick an engine in the browser and click Start.
    Requires aiortc/av (dev dependencies). Does not use Daily.
    """
    cfg = get_config()
    cfg.logging.level = log_level.value
    setup_logging(cfg.logging)

    # httpx logs every renderer request at INFO; demote to WARNING.
    import logging as _logging

    _logging.getLogger("httpx").setLevel(_logging.WARNING)
    _logging.getLogger("httpcore").setLevel(_logging.WARNING)

    if not _UI_HTML_PATH.exists():
        raise RuntimeError(f"UI HTML missing at {_UI_HTML_PATH}")

    app = _make_app(
        idle_timeout=idle_timeout,
        max_duration=max_duration,
    )
    _LOGGER.info("local-stream server starting", host=host, port=port)
    display_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    print(f"Open http://{display_host}:{port}/ in your browser (or the host's reachable address).")

    uvicorn.run(app, host=host, port=port, log_level=log_level.value.lower())


if __name__ == "__main__":
    typer.run(run_local_stream)
