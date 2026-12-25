"""Turn an nsys sqlite export into a short timeline a model can read.

Nsight writes the sqlite next to the .nsys-rep (`nsys export --type=sqlite`
or `nsys stats`). The text keeps every kernel in order and drops the
protobuf tables.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path


def _strings(con: sqlite3.Connection) -> dict[int, str]:
    return {i: v for i, v in con.execute("SELECT id, value FROM StringIds")}


def _ranges(con: sqlite3.Connection, strings: dict[int, str]) -> list[dict]:
    rows = []
    for start, end, text, text_id in con.execute(
        "SELECT start, end, text, textId FROM NVTX_EVENTS "
        "WHERE end IS NOT NULL AND end > start ORDER BY start"
    ):
        name = text or strings.get(text_id) or ""
        if not name or name.endswith(".so"):
            continue
        rows.append({"start": start, "end": end, "name": name})
    return rows


def _innermost(ranges: list[dict], t: int) -> str:
    best = None
    best_span = None
    for r in ranges:
        if r["start"] <= t < r["end"]:
            span = r["end"] - r["start"]
            if best_span is None or span < best_span:
                best = r["name"]
                best_span = span
    return best or ""


def _kernels(con: sqlite3.Connection, strings: dict[int, str]) -> list[dict]:
    launch = {
        cid: t
        for cid, t in con.execute(
            "SELECT correlationId, MIN(start) FROM CUPTI_ACTIVITY_KIND_RUNTIME "
            "WHERE correlationId IS NOT NULL GROUP BY correlationId"
        )
    }
    out = []
    sql = (
        "SELECT start, end, deviceId, correlationId, gridX, gridY, gridZ, "
        "blockX, blockY, blockZ, registersPerThread, staticSharedMemory, "
        "dynamicSharedMemory, shortName "
        "FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"
    )
    for row in con.execute(sql):
        (
            start,
            end,
            device,
            correlation,
            gx,
            gy,
            gz,
            bx,
            by,
            bz,
            regs,
            smem_s,
            smem_d,
            name_id,
        ) = row
        out.append(
            {
                "start": start,
                "end": end,
                "dur_ns": end - start,
                "device": device,
                "grid": [gx, gy, gz],
                "block": [bx, by, bz],
                "regs": regs,
                "smem": (smem_s or 0) + (smem_d or 0),
                "name": strings.get(name_id, str(name_id)),
                "launch": launch.get(correlation, start),
            }
        )
    return out


def _dim(v: list[int]) -> str:
    if v[1] == 1 and v[2] == 1:
        return str(v[0])
    if v[2] == 1:
        return f"{v[0]}x{v[1]}"
    return f"{v[0]}x{v[1]}x{v[2]}"


def render(sqlite_path: Path) -> tuple[str, list[dict]]:
    con = sqlite3.connect(sqlite_path)
    strings = _strings(con)
    ranges = _ranges(con, strings)
    kernels = _kernels(con, strings)
    gpu = [name for (name,) in con.execute("SELECT name FROM TARGET_INFO_GPU")]
    con.close()
    if not kernels:
        raise SystemExit(f"no kernels in {sqlite_path}")

    origin = min(kernels[0]["start"], ranges[0]["start"] if ranges else kernels[0]["start"])
    devices = sorted({k["device"] for k in kernels})
    lines = [
        f"source: {sqlite_path.with_suffix('.nsys-rep').name}",
        f"sqlite: {sqlite_path.name}",
        f"gpus_visible_to_nsys: {', '.join(gpu)}",
        f"kernel_device_ids: {devices}",
        "clock: milliseconds after the earlier of the first kernel and the first NVTX range",
        "one kernel per line: t_ms  dur_us  grid  block  regs  smem_B  range  name",
        "t_ms is when the kernel started on the GPU",
        "range is the NVTX scope active at the cudaLaunch, which can be earlier",
        f"kernels: {len(kernels)}",
        "",
        "nvtx_ranges:",
    ]
    for r in ranges:
        host_ms = (r["end"] - r["start"]) / 1e6
        lines.append(
            f"  {r['name']:<22} {(r['start'] - origin) / 1e6:10.3f} ms"
            f"  host {host_ms:8.3f} ms"
        )
    lines.append("")

    events = []
    current = None
    ordered = sorted(kernels, key=lambda k: (k["launch"], k["start"]))
    for k in ordered:
        rng = _innermost(ranges, k["launch"])
        if rng != current:
            if current is not None:
                lines.append("")
            lines.append(f"## {rng or '(outside nvtx)'}")
            current = rng
        t_ms = (k["start"] - origin) / 1e6
        dur_us = k["dur_ns"] / 1e3
        line = (
            f"{t_ms:10.3f}  {dur_us:10.1f}  {_dim(k['grid']):>12}  {_dim(k['block']):>10}"
            f"  r{k['regs']:<3}  smem {k['smem']:<6}  {rng or '-':<22}  {k['name']}"
        )
        lines.append(line)
        events.append(
            {
                "t_ms": round(t_ms, 4),
                "dur_us": round(dur_us, 2),
                "grid": k["grid"],
                "block": k["block"],
                "regs": k["regs"],
                "smem": k["smem"],
                "range": rng,
                "name": k["name"],
                "launch_ms": round((k["launch"] - origin) / 1e6, 4),
            }
        )
    lines.append("")
    return "\n".join(lines) + "\n", events


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sqlite", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.sqlite:
        text, events = render(path)
        stem = path.with_suffix("")
        txt = Path(str(stem) + ".timeline.txt")
        js = Path(str(stem) + ".timeline.jsonl")
        txt.write_text(text)
        js.write_text("".join(json.dumps(e) + "\n" for e in events))
        print(f"{txt}  kernels={len(events)}  bytes={txt.stat().st_size}")
        print(f"{js}  bytes={js.stat().st_size}")


if __name__ == "__main__":
    main()
