"""Build the two question sets.

math:   short GSM8K questions (grade-school math), checked by the final number.
needle: long generated documents with one hidden access code, checked by the code.
"""

import argparse
import json
import random
import re
from pathlib import Path

import httpx

DATA_DIR = Path("data")
GSM8K_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/"
    "master/grade_school_math/data/test.jsonl"
)

# Word lists for the filler text of the needle documents.
CITIES = ["Utrecht", "Ghent", "Lyon", "Porto", "Bremen", "Turku", "Graz", "Leeds",
          "Malmo", "Bilbao", "Krakow", "Aarhus", "Lille", "Bergen", "Brno", "Cork"]
ITEMS = ["copper wire", "solar panels", "printer paper", "coffee beans", "bike tyres",
         "glass jars", "wool socks", "LED bulbs", "cardboard boxes", "garden hoses"]
ADJECTIVES = ["amber", "silent", "rapid", "northern", "hollow", "golden", "crimson",
              "quiet", "frozen", "bright", "distant", "hidden"]
ANIMALS = ["falcon", "otter", "lynx", "heron", "badger", "walrus", "gecko", "puffin",
           "marten", "ibis", "bison", "moth"]

FILLER_TEMPLATES = [
    "The warehouse in {city} received {n} crates of {item} on day {d}.",
    "Team {project} moved {n} units of {item} from {city} to {city2}.",
    "In {city}, the price of {item} rose by {n} percent last quarter.",
    "Project {project} reported {n} open tickets about {item}.",
    "A supplier near {city} delivered {n} pallets of {item} after a delay of {d} days.",
]


def build_math(n: int, seed: int) -> list[dict]:
    response = httpx.get(GSM8K_URL, timeout=30)
    response.raise_for_status()
    rows = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    random.Random(seed).shuffle(rows)

    questions = []
    for i, row in enumerate(rows[:n]):
        # The dataset answer ends with "#### <number>".
        answer = row["answer"].split("####")[-1].strip().replace(",", "")
        questions.append({"id": f"math-{i:03d}", "kind": "math",
                          "prompt": row["question"], "answer": answer})
    return questions


def project_name(rng: random.Random) -> str:
    return f"{rng.choice(ADJECTIVES)} {rng.choice(ANIMALS)}"


def filler_sentence(rng: random.Random) -> str:
    template = rng.choice(FILLER_TEMPLATES)
    city, city2 = rng.sample(CITIES, 2)
    # Filler numbers stay below 1000, so they never look like a 4-digit code.
    return template.format(city=city, city2=city2, item=rng.choice(ITEMS),
                           project=project_name(rng), n=rng.randint(2, 999),
                           d=rng.randint(1, 30))


def build_needle(n: int, seed: int, words: int) -> list[dict]:
    rng = random.Random(seed)
    questions = []
    for i in range(n):
        # Filler text of about `words` words.
        sentences = []
        while sum(len(s.split()) for s in sentences) < words:
            sentences.append(filler_sentence(rng))

        # One target project and three distractor projects, all with different codes.
        projects = set()
        while len(projects) < 4:
            projects.add(project_name(rng))
        target, *distractors = sorted(projects)
        rng.shuffle(distractors)
        codes = rng.sample(range(1000, 10000), 4)

        facts = [f"The access code for project {target} is {codes[0]}."]
        facts += [f"The access code for project {p} is {c}." for p, c in zip(distractors, codes[1:])]
        for fact in facts:
            sentences.insert(rng.randint(0, len(sentences)), fact)

        document = " ".join(sentences)
        prompt = (
            "Read the document and answer the question.\n\n"
            f"Document:\n{document}\n\n"
            f"Question: What is the access code for project {target}? "
            "Reply with the number only."
        )
        questions.append({"id": f"needle-{i:03d}", "kind": "needle",
                          "prompt": prompt, "answer": str(codes[0])})
    return questions


def build_longchat(n: int, seed: int, examples: int) -> list[dict]:
    """Math questions behind a long shared prompt of worked examples (about 6,000 tokens),
    like a customer whose app sends a long system prompt with every request."""
    url = GSM8K_URL.replace("test.jsonl", "train.jsonl")
    rows = [json.loads(line) for line in httpx.get(url, timeout=30).text.splitlines() if line]
    random.Random(seed).shuffle(rows)
    shots = []
    for row in rows[:examples]:
        steps, answer = row["answer"].split("####")
        steps = re.sub(r"<<.*?>>", "", steps).strip()
        shots.append(f"Problem: {row['question']}\n{steps}\nAnswer: {answer.strip()}")
    prefix = "Solved examples:\n\n" + "\n\n".join(shots) + "\n\nNow solve this problem.\n"
    return [{"id": q["id"].replace("math", "long"), "kind": "longchat",
             "prompt": prefix + "Problem: " + q["prompt"], "answer": q["answer"]}
            for q in build_math(n, seed)]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"wrote {len(rows)} rows to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--math", type=int, default=300, help="number of math questions")
    parser.add_argument("--needle", type=int, default=100, help="number of needle documents")
    parser.add_argument("--words", type=int, default=3000, help="filler words per document")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--longchat-only", action="store_true")
    parser.add_argument("--examples", type=int, default=40)
    args = parser.parse_args()
    if args.longchat_only:
        write_jsonl(DATA_DIR / "longchat.jsonl", build_longchat(args.math, args.seed, args.examples))
        return

    DATA_DIR.mkdir(exist_ok=True)
    write_jsonl(DATA_DIR / "math.jsonl", build_math(args.math, args.seed))
    write_jsonl(DATA_DIR / "needle.jsonl", build_needle(args.needle, args.seed, args.words))


if __name__ == "__main__":
    main()