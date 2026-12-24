"""Gemini Live Duplex 1 adapter. No network calls on import."""
import asyncio
import base64
import re
import time

MODEL = "gemini-live-duplex-1"
MAX_SECONDS = 30.0
CONNECT_SECONDS = 15.0


def _field(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _numeric_usage(value):
    """Keep provider usage numbers and nested structures, never free text."""
    if hasattr(value, "model_dump"):
        value = value.model_dump(exclude_none=True)
    if isinstance(value, dict):
        return {str(k): _numeric_usage(v) for k, v in value.items()
                if re.fullmatch(r"[A-Za-z_]+", str(k)) and
                isinstance(v, (int, float, dict, list))}
    if isinstance(value, list):
        return [_numeric_usage(v) for v in value if isinstance(v, (int, float, dict, list))]
    return value if isinstance(value, (int, float)) else None


async def session(key, io):
    """Run one bounded live interaction. io supplies paced audio and JPEGs."""
    from google import genai

    client = genai.Client(api_key=key, http_options={"api_version": "v1beta"})
    interaction = None
    live = None
    tasks = []
    receiver = None
    started = None
    ended = False
    try:
        async with asyncio.timeout(CONNECT_SECONDS):
            interaction = await client.aio.interactions.create(
                model=MODEL, store=False, api_version="v1beta",
                system_instruction=io.prompt,
                generation_config={"thinking_level": "low",
                                   "audio_config": {"input_stream": "audio/pcm;rate=16000",
                                                    "vad_mode": "auto"}},
            )
            context = client.aio.interactions.connect(interaction.id, api_version="v1beta")
            live = await context.__aenter__()
        started = time.monotonic()
        io.emit("ready", None)
        sources = {}
        model_parts = {}

        async def audio_send():
            pending = bytearray()
            while True:
                chunk = await io.audio()
                if chunk is None:
                    return
                pending.extend(chunk)
                # Google recommends 100–500 ms continuous chunks.
                while len(pending) >= 3200:
                    data = bytes(pending[:3200])
                    del pending[:3200]
                    io.emit("audio_send",len(data))
                    await live.send({"event_type": "input.audio.append",
                                     "data": base64.b64encode(data).decode("ascii")})
                    io.emit("audio_sent",len(data))

        async def video_send():
            last = 0.0
            while True:
                frame = await io.video()
                if frame is None:
                    return
                now = time.monotonic()
                if now - last < 1.0:
                    continue
                io.emit("video_send",len(frame))
                await live.send({"event_type": "input.video.append", "mime_type": "image/jpeg",
                                 "data": base64.b64encode(frame).decode("ascii")})
                io.emit("video_sent",len(frame))
                last = time.monotonic()

        async def receive():
            nonlocal ended
            async for event in live.receive():
                typ = _field(event, "event_type")
                if typ == "output.transcript.start":
                    sources[_field(event, "transcript_id")] = _field(event, "source")
                elif typ == "output.transcript.delta":
                    ident = _field(event, "transcript_id")
                    source = sources.get(ident)
                    if _field(event, "transcription_type") == "interim":
                        continue
                    value = _field(event, "text")
                    if not isinstance(value, str):
                        continue
                    if source == "model":
                        io.emit("model_text", value)
                        model_parts[ident] = model_parts.get(ident, "") + value
                    elif source == "user":
                        io.emit("user_text", value)
                elif typ == "output.transcript.stop":
                    ident = _field(event, "transcript_id")
                    value = model_parts.pop(ident, "")
                    sources.pop(ident, None)
                    match = re.fullmatch(r"\s*COMMAND\s+([ABCD])[.!]?\s*", value, re.I)
                    if match:
                        io.emit("command", match.group(1).upper())
                elif typ == "output.audio.append":
                    data = _field(event, "data")
                    if data:
                        io.emit("model_audio", base64.b64decode(data, validate=True))
                elif typ in ("interaction.status_update", "interaction.completed",
                             "interaction.canceled"):
                    usage = _field(event, "usage") or _field(event, "usage_metadata")
                    if usage is not None:
                        io.emit("usage", _numeric_usage(usage))
                    if typ in ("interaction.completed", "interaction.canceled"):
                        io.emit("closed",True)
                        ended = True
                        return
                elif typ == "error":
                    io.emit("error", "google_protocol_error")
                    return
                elif typ == "interaction.requires_reconnection":
                    io.emit("error", "google_reconnection_required")
                    return

        tasks = [asyncio.create_task(f()) for f in (audio_send, video_send, receive)]
        receiver = tasks[2]
        # Video may naturally end independently; audio or receive ending ends the episode.
        deadline = started + MAX_SECONDS
        active = set(tasks)
        while tasks[0] in active and tasks[2] in active:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                io.emit("error", "google_session_timeout")
                break
            done, active = await asyncio.wait(active, timeout=remaining,
                                              return_when=asyncio.FIRST_COMPLETED)
            if not done:
                io.emit("error", "google_session_timeout")
                break
            for task in done:
                task.result()
    except asyncio.CancelledError:
        raise
    except Exception as err:
        io.emit("error", "google_"+type(err).__name__+"_"+str(getattr(err,"code",0))[:4])
    finally:
        for task in tasks:
            if task is not receiver:
                task.cancel()
        if live is not None:
            if not ended:
                try:
                    await asyncio.wait_for(live.complete(), timeout=2)
                    if receiver is not None and not receiver.done():
                        await asyncio.wait_for(asyncio.shield(receiver), timeout=2)
                except Exception:
                    pass
            try:
                await asyncio.wait_for(context.__aexit__(None, None, None), timeout=2)
            except Exception:
                pass
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        try:
            await client.aio.aclose()
        except Exception:
            pass
        io.emit("ended", None)
