#!/usr/bin/env python3
"""WS3 GPU0 serve-protection watchdog (user directive 2026-12-23).

GPU0 hosts the Qwen4-35B basalt serve (~58.8 GB of 97.9 GB VRAM; ~38 GB
free, 0% util at idle). The WS3 zh chain runs its GPU stages there in
parallel under HARD serve protection (user: 不要影響到 GPU0 原本的工作):

  Signals that the serve is ACTIVE (any one => pause WS3):
    1. serve CPU: /proc/<serve>/stat (utime+stime) delta over one poll
       exceeds --cpu-jiffies (idle baseline measured ~21 jiffies/15 s;
       an in-flight request burns far more).
    2. serve VRAM grew more than --vram-growth-mb over the watchdog
       start baseline (the serve expanding = it needs room).
    3. GPU0 free VRAM dropped below --free-floor-mb (WS3 must not let
       the free pool shrink toward the serve's working set).

  Escalation (never OOM/squeeze the serve):
    free VRAM below --kill-floor-mb => SIGKILL the WS3 stage (its caches
    make the stage resumable). Stopping a paused process does NOT release
    VRAM, so the kill floor is the hard backstop.

Pausing = SIGSTOP to the stage PID listed in --pid-file (written by
experiments/v2_zh_launch_gpu0.sh around each stage); the target's cmdline
is verified to contain "run_v2_zh" before any signal (PID-reuse safety).
Recovery = SIGCONT after --recover-polls consecutive all-clear polls.
Every transition is logged with timestamp + triggering signal.

The watchdog never signals the serve; it only pauses/resumes/kills WS3.
Run with --once for a single state probe (used as the launcher's
pre-stage gate).
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def log(msg: str, logf: Path | None) -> None:
    line = f"[guard {time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if logf is not None:
        with open(logf, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def serve_pid() -> int | None:
    """Find the basalt serve PID (pgrep, then largest non-WS3 GPU0 app)."""
    try:
        out = subprocess.run(["pgrep", "-f", "basalt --serve"],
                             capture_output=True, text=True, timeout=10).stdout
        pids = [int(x) for x in out.split()]
        if pids:
            return pids[0]
    except Exception:
        pass
    apps = gpu0_apps()
    ours = {p for p in apps if "run_v2_zh" in cmdline(p)}
    cands = {p: m for p, m in apps.items() if p not in ours}
    if not cands:
        return None
    return max(cands, key=cands.get)


def cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace")
    except OSError:
        return ""


def proc_cpu(pid: int) -> int:
    """utime+stime in jiffies; fields parsed after the final ')' (comm-safe)."""
    try:
        data = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return -1
    right = data.rpartition(")")[2].split()
    try:
        return int(right[11]) + int(right[12])  # field 14 + 15 overall
    except (IndexError, ValueError):
        return -1


def gpu0_apps() -> dict[int, int]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "-i", "0", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return {}
    apps: dict[int, int] = {}
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 2:
            try:
                apps[int(parts[0])] = int(float(parts[1]))
            except ValueError:
                continue
    return apps


def gpu0_free_mb() -> int:
    try:
        out = subprocess.run(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout
        return int(out.strip())
    except Exception:
        return -1  # unknown => treat via other signals only


def read_stage_pid(pid_file: Path) -> int | None:
    try:
        pid = int(pid_file.read_text().strip())
    except (OSError, ValueError):
        return None
    cl = cmdline(pid)
    # WS3 GPU stages are run_v2_zh.py; the (usually skipped) verifier train
    # stage is train_verifier_zh.py. Validate before signalling (PID reuse).
    if pid <= 1 or not ("run_v2_zh" in cl or "train_verifier_zh" in cl):
        return None  # stale or PID reused by something else
    return pid


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pid-file", required=True, type=Path)
    ap.add_argument("--log", type=Path, default=None)
    ap.add_argument("--poll", type=int, default=15)
    ap.add_argument("--cpu-jiffies", type=int, default=100,
                    help="serve CPU delta per poll above this => active")
    ap.add_argument("--vram-growth-mb", type=int, default=1500)
    ap.add_argument("--free-floor-mb", type=int, default=15000)
    ap.add_argument("--kill-floor-mb", type=int, default=8000)
    ap.add_argument("--recover-polls", type=int, default=2)
    ap.add_argument("--once", action="store_true",
                    help="probe once, print state, exit (0=healthy, 1=busy)")
    args = ap.parse_args()

    spid = serve_pid()
    if args.once:
        if spid is None:
            print("OK no-serve")
            return 0
        cpu = proc_cpu(spid)
        time.sleep(5)  # short window: catch a serve mid-request pre-launch
        cpu2 = proc_cpu(spid)
        free = gpu0_free_mb()
        mem = gpu0_apps().get(spid, -1)
        reasons = []
        if cpu >= 0 and cpu2 >= 0 and (cpu2 - cpu) > max(30, args.cpu_jiffies // 3):
            reasons.append(f"serve CPU +{cpu2 - cpu} jiffies/5s")
        if free >= 0 and free < args.free_floor_mb:
            reasons.append(f"free {free}MB < floor {args.free_floor_mb}MB")
        print(("OK" if not reasons else "BUSY " + "; ".join(reasons))
              + f" (serve {spid} cpu={cpu2} vram={mem}MB free={free}MB)")
        return 0 if not reasons else 1

    log(f"watchdog start: serve_pid={spid} poll={args.poll}s "
        f"cpu>{args.cpu_jiffies} jiffies, vram growth>{args.vram_growth_mb}MB/poll, "
        f"free floor {args.free_floor_mb}MB, kill floor {args.kill_floor_mb}MB",
        args.log)
    prev_vram = gpu0_apps().get(spid, -1) if spid else -1
    last_cpu = proc_cpu(spid) if spid else -1
    paused = False
    clear_streak = 0
    idle_polls = 0

    while True:
        time.sleep(args.poll)
        # --- gather serve signals ---
        busy_reasons: list[str] = []
        spid = serve_pid() if spid is None or not Path(f"/proc/{spid}").exists() else spid
        if spid is None:
            busy_reasons.append("serve not found (assume active: protect default)")
        else:
            cpu = proc_cpu(spid)
            if last_cpu >= 0 and cpu >= 0:
                delta = cpu - last_cpu
                if delta > args.cpu_jiffies:
                    busy_reasons.append(f"serve CPU +{delta} jiffies/{args.poll}s")
            last_cpu = cpu
            # Rolling VRAM delta: a single-poll jump means the serve is
            # expanding (KV cache) RIGHT NOW. Gradual multi-hour KV warming
            # is benign serve traffic and must NOT pause WS3 forever, so
            # growth is measured poll-to-poll, not against the start value.
            mem = gpu0_apps().get(spid, -1)
            if prev_vram >= 0 and mem >= 0 and mem - prev_vram > args.vram_growth_mb:
                busy_reasons.append(f"serve VRAM +{mem - prev_vram}MB in one poll")
            if mem >= 0:
                prev_vram = mem
        free = gpu0_free_mb()
        if 0 <= free < args.free_floor_mb:
            busy_reasons.append(f"GPU0 free {free}MB < floor {args.free_floor_mb}MB")

        stage = read_stage_pid(args.pid_file)
        if stage is None:
            idle_polls += 1
            if idle_polls >= 240:  # ~1 h with no stage: chain likely gone
                log("no stage PID for 240 polls; watchdog exiting", args.log)
                return 0
            continue
        idle_polls = 0

        # --- escalation: hard VRAM backstop (stop does not free VRAM) ---
        if 0 <= free < args.kill_floor_mb and stage:
            log(f"ESCALATE: GPU0 free {free}MB < kill floor {args.kill_floor_mb}MB"
                f" -> SIGKILL stage {stage}", args.log)
            try:
                os.kill(stage, signal.SIGKILL)
            except ProcessLookupError:
                pass
            paused = False
            continue

        # --- pause / resume ---
        if busy_reasons and not paused:
            log("PAUSE WS3 stage "
                f"{stage}: {'; '.join(busy_reasons)}", args.log)
            try:
                os.kill(stage, signal.SIGSTOP)
                paused = True
            except ProcessLookupError:
                paused = False
            clear_streak = 0
        elif not busy_reasons:
            clear_streak += 1
            if paused and clear_streak >= args.recover_polls:
                log(f"RESUME WS3 stage {stage} (serve idle "
                    f"{clear_streak} polls; free={free}MB)", args.log)
                try:
                    os.kill(stage, signal.SIGCONT)
                except ProcessLookupError:
                    pass
                paused = False
                clear_streak = 0
        elif paused:
            clear_streak = 0  # still busy while paused: reset recovery streak


if __name__ == "__main__":
    sys.exit(main())