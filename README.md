# agentic-inference-tuning

An agent that tunes an LLM inference server (llama.cpp) while the traffic changes,
compared with the default settings and a plain optimizer.

## Design rules

1. **The agent only sees what a real operator would see.**
   Server metrics, the server log, and per-request timings and token counts.
   It does not see request types, request ids, the traffic phases, or whether a
   single answer was correct. It must find patterns like "long prompts are slow"
   itself.

2. **Simplifications are allowed, but written down.** We trade some realism for a
   clear story and low-noise results. Current simplifications:
   - **Quality** is one number over all recent traffic, as if a sample of the
     traffic were graded. In production this would come from sampled grading.
   - **The traffic is replayed** from a fixed seed, so every method gets the same day.
   - **Temperature 0**, so answers repeat between runs.
   - **One machine** (an M1 Mac Mini) stands in for a GPU server.
   - **The agent sees per-request correctness.** In production this would be a
     sampled grader; here every request is graded.
   - **The score** is useful work delivered, in seconds: the sum over requests of
     unavoidable time × correct × (unavoidable time ÷ actual time). Long requests
     count more, as they need more server time. Unavoidable time comes from two
     speeds measured once on an empty default server: reading (prompt tokens/s)
     and writing (output tokens/s).
   - **The model is fixed** (Qwen3-4B Q4_K_M): the customer's choice, not an operations knob.
   - **The quality rule:** compared with the default config on the same questions
     (run `default-1`), correctness may drop at most 5 points over a 5-minute window.
     In production this would be a fixed test set or a canary check.
## Replay viewer

`replay/replay.html` replays the proof runs in a browser, offline: every request as a dot,
useful work and failed requests over time, each side's config, and the agent's reasoning
with short captions. Proofs 1, 2 and 4 and case 9, per seed or all seeds together.

    uv run python -m agentic_inference_tuning.replay   # rebuild from runs/

Captions live in `replay/captions.json`; the page layout in `replay/template.html`.
Keys: space plays and pauses, the arrow keys jump 15 s, a click on a chart jumps there.
