"""Send one question to the server and measure it."""

import asyncio
import json
import time
from pathlib import Path

import httpx

from agentic_inference_tuning.grade import is_correct

SYSTEM_PROMPTS = {
    "math": "Solve the problem with brief steps. End with a final line in the form: Answer: <number>",
    "needle": "You answer questions about documents. Reply with the number only.",
}
SYSTEM_PROMPTS["longchat"] = SYSTEM_PROMPTS["math"]
MAX_TOKENS = {"math": 256, "needle": 16, "longchat": 256}


RETRY_SECONDS = 120  # how long a request keeps trying while the server restarts


async def _attempt(client: httpx.AsyncClient, base_url: str, payload: dict, t0: float) -> dict:
    """One try. Returns the error (or None), whether a retry makes sense, and the answer."""
    out = {"error": None, "retry": False, "first": None, "parts": [], "usage": {}}
    try:
        async with client.stream("POST", f"{base_url}/v1/chat/completions",
                                 json=payload, timeout=600) as response:
            if response.status_code != 200:
                body = (await response.aread()).decode(errors="replace")
                out["error"] = f"HTTP {response.status_code}: {body[:300]}"
                out["retry"] = response.status_code == 503  # server is still loading
                return out
            # The server sends lines like "data: {...}" and ends with "data: [DONE]".
            async for line in response.aiter_lines():
                if line.startswith("error:"):
                    out["error"] = "stream error: " + line[len("error:"):].strip()[:300]
                    out["retry"] = "503" in line  # server is shutting down
                    break
                if not line.startswith("data: "):
                    continue
                data = line[len("data: "):]
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if "error" in chunk:
                    out["error"] = "stream error: " + json.dumps(chunk["error"])[:300]
                    out["retry"] = chunk["error"].get("code") == 503  # server is shutting down
                    break
                if chunk.get("usage"):
                    out["usage"] = chunk["usage"]
                for choice in chunk.get("choices", []):
                    delta = choice.get("delta", {}).get("content")
                    if delta:
                        if out["first"] is None:
                            out["first"] = time.perf_counter()
                        out["parts"].append(delta)
    except httpx.TransportError as exc:
        # The connection failed or was cut: the server is down or restarting.
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["retry"] = True
    except httpx.HTTPError as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    if out["error"] is None and not out["parts"]:
        out["error"] = "empty response"
    return out


async def send(client: httpx.AsyncClient, base_url: str, question: dict, gate=None) -> dict:
    """Send one question with streaming. Return a record with timings and correctness.

    Like a gateway, it retries while the server restarts (up to RETRY_SECONDS).
    All timings count from the first try, so the wait still counts as slowness.
    """
    kind = question["kind"]
    payload = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPTS[kind]},
            {"role": "user", "content": question["prompt"]},
        ],
        "temperature": 0,
        "max_tokens": MAX_TOKENS[kind],
        "stream": True,
        "stream_options": {"include_usage": True},  # token counts in the last piece
        "chat_template_kwargs": {"enable_thinking": False},  # Qwen3: no thinking
    }
    record = {"id": question["id"], "kind": kind, "start": time.time()}
    t0 = time.perf_counter()
    retries = 0
    gated = 0.0  # seconds spent waiting at the gate do not use up the retry time
    while True:
        out = await _attempt(client, base_url, payload, t0)
        if not out["retry"] or time.perf_counter() - t0 - gated > RETRY_SECONDS:
            break
        retries += 1
        await asyncio.sleep(0.5)
        if gate is not None:  # wait while the run clock is paused (server boot)
            g0 = time.perf_counter()
            await gate()
            gated += time.perf_counter() - g0

    end = time.perf_counter()
    text = "".join(out["parts"])
    record.update(
        error=out["error"],
        retries=retries,
        ttft=None if out["first"] is None else round(out["first"] - t0, 3),
        latency=round(end - t0, 3),
        prompt_tokens=out["usage"].get("prompt_tokens"),
        output_tokens=out["usage"].get("completion_tokens"),
        correct=out["error"] is None and is_correct(question["answer"], text),
        text=text,
    )
    return record


async def _demo(base_url: str) -> None:
    """Send 3 math questions and 1 needle question, one after another."""
    def load(name: str, n: int) -> list[dict]:
        with Path("data", name).open() as f:
            return [json.loads(line) for line in f][:n]

    questions = load("math.jsonl", 3) + load("needle.jsonl", 1)
    async with httpx.AsyncClient() as client:
        for question in questions:
            r = await send(client, base_url, question)
            print(f"{r['id']:11} ttft={r['ttft']}s latency={r['latency']}s "
                  f"tokens={r['prompt_tokens']}->{r['output_tokens']} correct={r['correct']} "
                  f"error={r['error']}")


if __name__ == "__main__":
    asyncio.run(_demo("http://localhost:8080"))