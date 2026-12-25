# agentic-inference-tuning

An AI agent that tunes a live LLM server (llama.cpp) while the traffic changes. It reads the metrics and logs, changes the settings, and learns from what happens.

When 7,000-token documents hit a server set up for short chats (16 parallel slots of 2,048 tokens), the agent finds the cause of the failed requests, finds how many larger slots fit in 16 GB of memory, and restarts the server with 6 or 7 slots of 8,192 tokens.

![Results](docs/results.svg)

Goodput is the share of requests that are answered correctly and on time. It is averaged over two kinds of traffic: short chats and long documents.

- **Changing traffic:** the agent reached 84% in all three runs. The best fixed setting we tried reached 42%.
- **Offline tuning:** the agent found a better setting within 5 tries than Optuna found in 20.

These are small tests: one model (Qwen3-4B) on one M1 Mac Mini, with 222 requests per day.

## Design rules

1. **The agent only sees what a real operator would see.**
   Server metrics, the server log, and per-request timings and token counts.
   It does not see request ids or the traffic phases. It must find patterns like
   "long prompts are slow" itself.

2. **Simplifications are allowed, but written down.** We trade some realism for a
   clear story and low-noise results. Current simplifications:
   - **Quality** is one number over all recent traffic, as if a sample of the
     traffic were graded. In production this would come from sampled grading.
   - **The traffic is replayed** from a fixed seed, so every method gets the same day.
   - **Temperature 0**, so answers repeat between runs.
   - **One machine** (an M1 Mac Mini) stands in for a GPU server.
   - **The agent sees per-request correctness.** In production this would be a
     sampled grader; here every request is graded.
   - **The score** is goodput: the share of requests that are correct and on time.
     A chat is on time if the first token comes within 10 s, a document if the full
     answer comes within 120 s. The score is the mean of the two kinds.
   - **The model is fixed** (Qwen3-4B Q4_K_M): the customer's choice, not an operations knob.
   - **The quality rule:** compared with the default config on the same questions
     (run `default-1`), correctness may drop at most 5 points over a 5-minute window.
     In production this would be a fixed test set or a canary check.

## Replay viewer

Download `replay/replay.html` and open it in a browser. It replays four experiments offline:
adapting to traffic, recovering from a crash, tuning in few tries, and learning from earlier days.
You see every request, the settings, and the agent's reasoning.

    uv run python -m agentic_inference_tuning.replay   # rebuild from runs/

Captions live in `replay/captions.json`; the page layout in `replay/template.html`.
Keys: space plays and pauses, the arrow keys jump 15 s, a click on a chart jumps there.
