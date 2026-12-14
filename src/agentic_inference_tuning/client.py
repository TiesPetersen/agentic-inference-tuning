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
MAX_TOKENS = {"math": 256, "needle": 16}


async def send(client: httpx.AsyncClient, base_url: str, question: dict) -> dict:
    """Send one question with streaming. Return a record with timings and correctness."""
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
    record = {"id": question["id"], "kind": kind, "start": time.time(), "error": None}
    t0 = time.perf_counter()
    first = None
    parts = []
    usage = {}

    try:
        async with client.stream("POST", f"{base_url}/v1/chat/completions",
                                 json=payload, timeout=600) as response:
            if response.status_code != 200:
                body = (await response.aread()).decode(errors="replace")
                record["error"] = f"HTTP {response.status_code}: {body[:300]}"
            else:
                # The server sends lines like "data: {...}" and ends with "data: [DONE]".
                async for line in response.aiter_lines():
                    if line.startswith("error:"):
                        record["error"] = "stream error: " + line[len("error:"):].strip()[:300]
                        break
                    if not line.startswith("data: "):
                        continue
                    data = line[len("data: "):]
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    if "error" in chunk:
                        record["error"] = "stream error: " + json.dumps(chunk["error"])[:300]
                        break
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    for choice in chunk.get("choices", []):
                        delta = choice.get("delta", {}).get("content")
                        if delta:
                            if first is None:
                                first = time.perf_counter()
                            parts.append(delta)
    except httpx.HTTPError as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"

    if record["error"] is None and not parts:
        record["error"] = "empty response"
    end = time.perf_counter()
    text = "".join(parts)
    record.update(
        ttft=None if first is None else round(first - t0, 3),
        latency=round(end - t0, 3),
        prompt_tokens=usage.get("prompt_tokens"),
        output_tokens=usage.get("completion_tokens"),
        correct=record["error"] is None and is_correct(question["answer"], text),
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