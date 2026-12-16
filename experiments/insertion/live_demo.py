"""One moving simulated Panda. Offline by default. A live session requires --live."""

import argparse
import asyncio
import json
import time
from contextlib import suppress

import numpy as np
from controller import DESCENT, grade, line
from plant import Trial

from srua import gemini

DT = 0.002


async def fake(delay):
    await asyncio.sleep(delay / 1000)
    return gemini.Edit("RIGHT")


async def run(arm, session, k, delay):
    start = time.perf_counter()
    sent = arrival = applied = task = command = None
    status = "waiting"
    worst_lag = 0.0
    path = DESCENT
    for tick in range(240):
        await asyncio.sleep(max(0, start + tick * 0.01 * k - time.perf_counter()))
        now = time.perf_counter()
        worst_lag = max(worst_lag, now - start - tick * 0.01 * k)
        if tick == 76:
            sent = now

            async def listen():
                value = (
                    await gemini.request(session, "RIGHT")
                    if session is not None
                    else await fake(delay)
                )
                return time.perf_counter(), value

            task = asyncio.create_task(listen())
        if task is not None and task.done() and status == "waiting":
            try:
                ready, command = task.result()
                arrival = (ready - sent) * 1000 if command else None
                status = "valid" if command else "empty"
            except Exception:
                # The physics clock continues even if no command is usable.
                status = "request_error"
            if command is not None:
                applied = 10 * tick
                t = applied / 1000
                x = 6 if command.direction == "RIGHT" else -6
                z = line(t, DESCENT)[1]
                # One direct revision. The reference is continuous at takeover.
                path = [(t, 0.0, z), (t + 0.12, x, line(t + 0.12, DESCENT)[1]), (2.52, x, -49.0)]
        for j in range(5):
            arm.step(*line(tick * 0.01 + j * DT, path))
    await asyncio.sleep(max(0, start + 2.4 * k - time.perf_counter()))
    result = grade(np.asarray(arm.lines), DT, 2.4)
    if status == "waiting":
        status = "no_dispatch"
        if task.done():
            try:
                ready, command = task.result()
                arrival = (ready - sent) * 1000 if command else None
            except Exception:
                status = "request_error"
        else:
            task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task
    print(
        json.dumps(
            dict(
                source="Gemini Live" if session is not None else "synthetic clock",
                k=k,
                cue_sim_ms=760,
                status=status,
                reply_wall_ms=arrival,
                apply_sim_ms=applied,
                max_tick_lag_wall_ms=1000 * worst_lag,
                direction=command.direction if command else None,
                **result,
            ),
            indent=2,
        )
    )
    if session is not None and command is not None:
        await gemini.receipt(session, command, applied is not None, result["passed"])
    return status


async def main(args):
    arm = Trial(1800, -1, DT)
    if not args.live:
        return await run(arm, None, args.k, args.synthetic_ms)
    async with gemini.connect() as session:
        return await run(arm, session, args.k, None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, choices=[1, 2, 4, 8], default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="Start one billable Google Live session")
    mode.add_argument("--synthetic-ms", type=int, default=140, help="Local test delay, no API")
    args = parser.parse_args()
    if args.synthetic_ms < 0:
        parser.error("Delay cannot be negative")
    if args.live:
        import os

        if not os.environ.get("GEMINI_API_KEY"):
            parser.error("Set GEMINI_API_KEY for --live")
    try:
        status = asyncio.run(main(args))
    except Exception as exc:
        if not args.live:
            raise
        raise SystemExit(
            f"Live demo failed ({type(exc).__name__}). Check SDK, access and network."
        ) from None
    if status != "valid":
        raise SystemExit(2)
