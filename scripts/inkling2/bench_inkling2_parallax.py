"""Coherence, DSpark acceptance, prefill, concurrency, and Tetris benchmark for Inkling-2-Small SM103 Parallax."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import struct
import sys
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor

BASE = "http://127.0.0.1:18090"
MODEL = "Inkling-2-Small-NVFP4-CSF"


def get_metrics() -> dict[str, float]:
    out = {}
    try:
        with urllib.request.urlopen(f"{BASE}/metrics", timeout=5) as r:
            for line in r.read().decode().splitlines():
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        out[parts[0]] = float(parts[-1])
                    except ValueError:
                        pass
    except Exception:
        pass
    return out


def chat_stream(messages, *, max_tokens=256, temperature=1.0, top_p=0.95):
    payload = json.dumps({
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    content_parts = []
    reasoning_parts = []
    usage = None
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (c or rc) and t_first is None:
                    t_first = time.perf_counter()
                if c:
                    content_parts.append(c)
                if rc:
                    reasoning_parts.append(rc)
    t_end = time.perf_counter()
    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    decode_s = max(1e-6, t_end - (t_first if t_first is not None else t0))
    total_s = t_end - t0
    ptok = (usage or {}).get("prompt_tokens", 0)
    ctok = (usage or {}).get("completion_tokens", 0)
    rtok = ((usage or {}).get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    return {
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "reasoning_tokens": rtok,
        "ttft_s": ttft,
        "decode_s": decode_s,
        "total_s": total_s,
        "decode_tps": max(0, ctok - 1) / decode_s if ctok > 1 else ctok / total_s,
        "prefill_tps": ptok / ttft if ttft > 0 else 0.0,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
    }


def spec_delta(m0, m1):
    # Look for Flare speculative and Parallax mover counters in /metrics
    keys = [
        k for k in m1
        if any(tag in k.lower() for tag in ("spec", "draft", "accept", "mover", "parallax", "swap", "rcu", "error"))
    ]
    return {k: m1.get(k, 0.0) - m0.get(k, 0.0) for k in keys if m1.get(k, 0.0) != m0.get(k, 0.0)}


def run_sanity():
    print("=== 1. SANITY & COHERENCE CHECKS ===", flush=True)
    m0 = get_metrics()
    r1 = chat_stream([{"role": "user", "content": "What is 17 * 29? Answer with just the number."}], max_tokens=256, temperature=0.0)
    m1 = get_metrics()
    print(f"[Math] prompt={r1['prompt_tokens']} comp={r1['completion_tokens']} (reason={r1['reasoning_tokens']}) "
          f"TTFT={r1['ttft_s']*1000:.1f}ms decode={r1['decode_tps']:.1f} tok/s", flush=True)
    print(f"  reasoning[:160]: {r1['reasoning'][:160]!r}", flush=True)
    print(f"  content: {r1['content']!r}", flush=True)
    sd = spec_delta(m0, m1)
    if sd:
        print(f"  spec_metrics: {sd}", flush=True)

    r2 = chat_stream(
        [{"role": "user", "content": "Write a concise Python function implementing binary search with type hints and a 2-line docstring."}],
        max_tokens=512, temperature=0.0,
    )
    print(f"[Code] prompt={r2['prompt_tokens']} comp={r2['completion_tokens']} (reason={r2['reasoning_tokens']}) "
          f"TTFT={r2['ttft_s']*1000:.1f}ms decode={r2['decode_tps']:.1f} tok/s", flush=True)
    print(f"  content[:300]: {r2['content'][:300]!r}", flush=True)


def _make_quadrant_png_data_uri(width: int = 320, height: int = 320) -> str:
    rows = []
    half_h, half_w = height // 2, width // 2
    for y in range(height):
        row = bytearray([0])  # filter type 0
        for x in range(width):
            if y < half_h and x < half_w:
                row.extend((255, 0, 0))       # top-left: red
            elif y < half_h:
                row.extend((0, 255, 0))       # top-right: green
            elif x < half_w:
                row.extend((0, 0, 255))       # bottom-left: blue
            else:
                row.extend((255, 255, 0))     # bottom-right: yellow
        rows.append(bytes(row))
    raw = b"".join(rows)

    def _chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw, 6)) + _chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def run_vision_check():
    print("\n=== 1B. MULTIMODAL VISION CHECK (SM103 23-Layer Vision + tml-fa4) ===", flush=True)
    uri = _make_quadrant_png_data_uri(320, 320)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": uri}},
                {
                    "type": "text",
                    "text": (
                        "What are the exact colors of the four quadrants (top-left, top-right, "
                        "bottom-left, bottom-right) in this image? Reply concisely."
                    ),
                },
            ],
        }
    ]
    r = chat_stream(messages, max_tokens=256, temperature=0.0)
    combined = (r["content"] + " " + r["reasoning"]).lower()
    hits = {c: (c in combined) for c in ("red", "green", "blue", "yellow")}
    print(
        f"[Vision] prompt={r['prompt_tokens']} comp={r['completion_tokens']} (reason={r['reasoning_tokens']}) "
        f"TTFT={r['ttft_s']*1000:.1f}ms decode={r['decode_tps']:.1f} tok/s quadrant_hits={hits}",
        flush=True,
    )
    print(f"  content: {r['content']!r}", flush=True)


def run_prefill_bench():
    print("\n=== 2. STANDALONE COLD PREFILL BENCHMARK (tml-fa4 + SM103 Parallax) ===", flush=True)
    base_chunk = (
        "Distributed GPU inference systems balance memory bandwidth, compute utilization, "
        "tensor core occupancy, KV cache locality, and inter-device synchronization across "
        "heterogeneous accelerators. "
    )
    for idx, target_k in enumerate((8, 32, 64, 128)):
        # Unique salt per run so prefix cache is 100% cold!
        salt = f"[COLD-RUN-{idx}-{time.time_ns()}] "
        reps = int(target_k * 1024 / 27)
        prompt = salt + (base_chunk * reps) + f"\nSummarize the main theme in 5 words. (id={idx})"
        r = chat_stream([{"role": "user", "content": prompt}], max_tokens=8, temperature=0.0)
        print(f"  ctx~{target_k:3d}K (actual={r['prompt_tokens']:6d} tok): "
              f"TTFT={r['ttft_s']:6.3f}s  prefill={r['prefill_tps']:8.1f} tok/s", flush=True)


def run_concurrency_bench():
    print("\n=== 3. DECODE THROUGHPUT MATRIX (C=1, 4, 8, 16) ===", flush=True)
    prompts = [
        "Explain how a lock-free ring buffer works in C++ with memory ordering details.",
        "Describe the architecture of a modern LSM-tree storage engine with compaction strategies.",
        "Explain how Raft consensus handles leader election and log replication under partitions.",
        "Write a detailed explanation of B+ tree node splitting and concurrency control with latch crabbing.",
    ]
    for C in (1, 4, 8, 16):
        m0 = get_metrics()
        t0 = time.perf_counter()
        def _one(i):
            salt = f"[CONC-C{C}-{i}-{time.time_ns()}] "
            return chat_stream(
                [{"role": "user", "content": salt + prompts[i % len(prompts)]}],
                max_tokens=256, temperature=0.7,
            )
        with ThreadPoolExecutor(max_workers=C) as ex:
            results = list(ex.map(_one, range(C)))
        wall = time.perf_counter() - t0
        m1 = get_metrics()
        tot_comp = sum(r["completion_tokens"] for r in results)
        avg_tps = sum(r["decode_tps"] for r in results) / len(results)
        agg_tps = tot_comp / wall
        sd = spec_delta(m0, m1)
        acc_str = ""
        for k_acc in sd:
            if "accept" in k_acc.lower():
                acc_str += f" {k_acc}={sd[k_acc]:.0f}"
        print(f"  C={C:2d}: per-req={avg_tps:6.1f} tok/s | agg={agg_tps:7.1f} tok/s | "
              f"total_comp={tot_comp:5d} in {wall:5.2f}s{acc_str}", flush=True)


def run_tetris():
    print("\n=== 4. UNBOUNDED TETRIS BENCHMARK ===", flush=True)
    m0 = get_metrics()
    r = chat_stream(
        [{"role": "user", "content": "build me a really awesome tetris in a single self-contained HTML file"}],
        max_tokens=32768, temperature=1.0, top_p=0.95,
    )
    m1 = get_metrics()
    sd = spec_delta(m0, m1)
    rounds = sd.get("flare_draft_request_rounds_total", 0.0)
    acc = sd.get("flare_accepted_draft_tokens_total", 0.0)
    mean_acc = (acc / rounds + 1.0) if rounds > 0 else 1.0
    print(f"  prompt={r['prompt_tokens']} comp={r['completion_tokens']} (reasoning={r['reasoning_tokens']}, content={r['completion_tokens']-r['reasoning_tokens']}) "
          f"TTFT={r['ttft_s']*1000:.1f}ms wall={r['total_s']:.2f}s decode={r['decode_tps']:.1f} tok/s "
          f"(DSpark mean_emit={mean_acc:.2f} tok/round over {int(rounds)} draft rounds)", flush=True)
    for k in sorted(sd):
        if "gpu_nanoseconds" in k or "rounds_total" in k or "emitted_tokens" in k:
            print(f"    {k}: {sd[k]:.0f}", flush=True)
    out_path = os.environ.get("TETRIS_HTML_OUT", "inkling2_parallax_tetris.html")
    txt = r["content"]
    if "```html" in txt:
        html = txt.split("```html", 1)[1].split("```", 1)[0].strip()
    elif "<!DOCTYPE" in txt or "<html" in txt:
        html = txt
    else:
        html = txt
    with open(out_path, "w") as f:
        f.write(html)
    has_canvas = "<canvas" in html.lower()
    has_script = "<script" in html.lower()
    print(f"  saved {len(html)} bytes to {out_path} (has_canvas={has_canvas}, has_script={has_script})", flush=True)


def run_longctx_spec_stress():
    print("\n=== 5. LONG-CONTEXT SPECULATIVE DECODE STRESS (73K, 128K, 256K) ===", flush=True)
    base_blocks = (
        "Section A: Distributed consensus uses quorum intersection to preserve safety across network partitions. ",
        "Section B: Kernel launch latency on Blackwell SM103 shrinks under programmatic dependent launch. ",
        "Section C: Hierarchical MoE expert caching separates HBM residency from pinned host memory tiers. ",
        "Section D: Speculative verification commits accepted tokens atomically across sliding KV rings. ",
    )
    for idx, target_k in enumerate((73, 128, 256)):
        salt = f"[LONGCTX-{target_k}K-{idx}-{time.time_ns()}] "
        secret = f"PASSCODE-{7000 + target_k * 13 + idx}"
        unit = "".join(base_blocks)
        reps = max(1, int((target_k * 1024) / 76))
        half = reps // 2
        prompt = (
            salt
            + (unit * half)
            + f"\nCRITICAL FACT: The exact verification token is {secret}.\n"
            + (unit * (reps - half))
            + "\nState the exact verification token and then write a 6-bullet technical summary of Sections A-D."
        )
        m0 = get_metrics()
        r = chat_stream([{"role": "user", "content": prompt}], max_tokens=256, temperature=0.0)
        m1 = get_metrics()
        sd = spec_delta(m0, m1)
        rounds = sd.get("flare_draft_request_rounds_total", 0.0)
        acc = sd.get("flare_accepted_draft_tokens_total", 0.0)
        mean_emit = (acc / rounds + 1.0) if rounds > 0 else 1.0
        hit_passcode = secret in (r["content"] + r["reasoning"])
        print(
            f"  ctx~{target_k:3d}K (actual={r['prompt_tokens']:6d} tok, comp={r['completion_tokens']:3d}): "
            f"TTFT={r['ttft_s']:6.2f}s prefill={r['prefill_tps']:8.1f} tok/s "
            f"decode={r['decode_tps']:6.1f} tok/s mean_emit={mean_emit:.2f} passcode_hit={hit_passcode}",
            flush=True,
        )
        for k in sorted(sd):
            if any(tag in k.lower() for tag in ("mover", "swap", "rcu", "error", "invalid", "reject")):
                print(f"    {k}: {sd[k]:.0f}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "sanity"):
        run_sanity()
    if mode in ("all", "vision"):
        run_vision_check()
    if mode in ("all", "prefill"):
        run_prefill_bench()
    if mode in ("all", "concurrency"):
        run_concurrency_bench()
    if mode in ("all", "tetris"):
        run_tetris()
    if mode in ("all", "longctx"):
        run_longctx_spec_stress()
