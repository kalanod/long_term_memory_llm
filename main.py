import random
import re
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple
from collections import Counter
import json
import csv

random.seed(42)

USER_FACT_PATTERNS = [
    "favorite color is {color}",
    "live in {city}",
    "favorite food is {food}",
    "pet is a {pet}",
    "allergic to {allergy}",
    "birthday is {birthday}",
]

COLORS = ["blue", "green", "red", "purple", "orange", "teal"]
CITIES = ["Paris", "Berlin", "Nairobi", "Tokyo", "Austin", "Cairo"]
FOODS = ["sushi", "pizza", "tacos", "ramen", "falafel", "pasta"]
PETS = ["cat", "dog", "parrot", "hamster", "turtle", "bunny"]
ALLERGIES = ["peanuts", "pollen", "gluten", "shellfish", "dairy", "soy"]
BIRTHDAYS = ["Jan 5", "Feb 14", "Mar 3", "Apr 20", "May 9", "Jun 30"]


@dataclass
class Turn:
    speaker: str
    text: str


@dataclass
class Dialogue:
    dialogue_id: str
    turns: List[Turn]
    query_turn: int
    ground_truth_answer: str
    required_fact: str


class MemoryStrategy:
    name: str

    def build_memory(self, dialogue: Dialogue) -> List[str]:
        raise NotImplementedError

    def note_memory(self) -> Any:
        return None


class SlidingWindowMemory(MemoryStrategy):
    def __init__(self, window_size: int = 6):
        self.window_size = window_size
        self.name = f"SlidingWindow_{window_size}"

    def build_memory(self, dialogue: Dialogue) -> List[str]:
        return [t.text for t in dialogue.turns[max(0, dialogue.query_turn - self.window_size):dialogue.query_turn]]


class SummarizationMemory(MemoryStrategy):
    def __init__(self, summary_every: int = 4):
        self.summary_every = summary_every
        self.name = f"Summarization_every_{summary_every}"

    def build_memory(self, dialogue: Dialogue) -> List[str]:
        summaries: List[str] = []
        buffer: List[str] = []
        for idx, turn in enumerate(dialogue.turns[: dialogue.query_turn]):
            if turn.speaker == "user":
                fact = extract_fact(turn.text)
                if fact:
                    summaries.append(fact)
            buffer.append(turn.text)
            if (idx + 1) % self.summary_every == 0:
                summaries.append(summarize_buffer(buffer))
                buffer = []
        if buffer:
            summaries.append(summarize_buffer(buffer))
        return summaries


class RetrievalMemory(MemoryStrategy):
    def __init__(self, top_k: int = 4):
        self.top_k = top_k
        self.name = f"Retrieval_top_{top_k}"
        self.last_retrieved: List[str] = []

    def build_memory(self, dialogue: Dialogue) -> List[str]:
        query = dialogue.turns[dialogue.query_turn].text
        past_texts = [t.text for t in dialogue.turns[: dialogue.query_turn]]
        ranked = rank_by_similarity(query, past_texts)
        self.last_retrieved = [txt for txt, _ in ranked[: self.top_k]]
        return self.last_retrieved

    def note_memory(self) -> List[str]:
        return self.last_retrieved


def extract_fact(text: str) -> str:
    patterns = {
        "favorite color": r"favorite color is (?P<fact>[^\.!?]+)",
        "live in": r"live in (?P<fact>[^\.!?]+)",
        "favorite food": r"favorite food is (?P<fact>[^\.!?]+)",
        "pet": r"pet is a (?P<fact>[^\.!?]+)",
        "allergic": r"allergic to (?P<fact>[^\.!?]+)",
        "birthday": r"birthday is (?P<fact>[^\.!?]+)",
    }
    for _, pattern in patterns.items():
        match = re.search(pattern, text)
        if match:
            fact = match.group("fact").strip()
            return f"User's {pattern.split(' is ')[0]} is {fact}."
    return ""


def summarize_buffer(buffer: List[str]) -> str:
    if not buffer:
        return ""
    important = [b for b in buffer if any(keyword in b for keyword in ["favorite", "live", "allergic", "pet", "birthday"])]
    if important:
        return "Summary: " + " | ".join(important)
    return "Summary: " + buffer[-1]


def rank_by_similarity(query: str, docs: List[str]) -> List[Tuple[str, float]]:
    query_terms = set(tokenize(query))
    ranked = []
    for doc in docs:
        doc_terms = set(tokenize(doc))
        score = jaccard(query_terms, doc_terms)
        ranked.append((doc, score))
    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked


def tokenize(text: str) -> List[str]:
    cleaned = re.sub(r"[^a-zA-Z0-9 ]", "", text.lower())
    return [t for t in cleaned.split() if t]


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def generate_synthetic_dialogues(num_dialogues: int = 25) -> List[Dialogue]:
    dialogues: List[Dialogue] = []
    for i in range(num_dialogues):
        fact_template = random.choice(USER_FACT_PATTERNS)
        fact_value = choose_fact_value(fact_template)
        fact_sentence = f"I {fact_template.format(**fact_value)}."
        required_fact = fact_sentence.replace("I ", "").strip().rstrip(".")

        turns = []
        filler_count = random.randint(6, 10)
        insertion_point = random.randint(1, filler_count // 2)
        for j in range(filler_count):
            if j == insertion_point:
                turns.append(Turn("user", fact_sentence))
                turns.append(Turn("assistant", "Got it!"))
            else:
                turns.extend(generate_filler_turns())
        query_turn = len(turns)
        turns.append(Turn("user", build_query_from_fact(required_fact)))

        ground_truth = build_ground_truth_answer(required_fact)
        dialogues.append(Dialogue(
            dialogue_id=f"dlg_{i+1:02d}",
            turns=turns,
            query_turn=query_turn,
            ground_truth_answer=ground_truth,
            required_fact=required_fact,
        ))
    return dialogues


def choose_fact_value(template: str) -> Dict[str, str]:
    return {
        "color": random.choice(COLORS),
        "city": random.choice(CITIES),
        "food": random.choice(FOODS),
        "pet": random.choice(PETS),
        "allergy": random.choice(ALLERGIES),
        "birthday": random.choice(BIRTHDAYS),
    }


def generate_filler_turns() -> List[Turn]:
    user_phrases = [
        "How's the weather today?",
        "Tell me a short joke.",
        "What's a quick workout routine?",
        "Do you know any trivia about space?",
    ]
    assistant_phrases = [
        "Here's something fun!",
        "Sure, happy to help!",
        "Let me think about that.",
        "Absolutely, here's an idea.",
    ]
    return [
        Turn("user", random.choice(user_phrases)),
        Turn("assistant", random.choice(assistant_phrases)),
    ]


def build_query_from_fact(required_fact: str) -> str:
    if "favorite color" in required_fact:
        return "Remind me, what is my favorite color?"
    if "live in" in required_fact:
        return "Which city do I live in?"
    if "favorite food" in required_fact:
        return "What food do I like the most?"
    if "pet is" in required_fact:
        return "What pet do I have?"
    if "allergic" in required_fact:
        return "What am I allergic to?"
    if "birthday" in required_fact:
        return "When is my birthday?"
    return "What did I mention earlier?"


def build_ground_truth_answer(required_fact: str) -> str:
    return f"You told me your {required_fact}."


def generate_response(memory: List[str], query: str) -> str:
    memory_text = " \n ".join(memory)
    fact = extract_fact(memory_text)
    if not fact:
        fact = naive_fact_search(memory_text)
    if fact:
        cleaned_fact = fact.replace("User's ", "").rstrip(".")
        return f"You mentioned that {cleaned_fact}."
    return "I'm not sure, you might need to remind me."


def naive_fact_search(text: str) -> str:
    patterns = [
        r"favorite color is ([^\.\!\?]+)",
        r"live in ([^\.\!\?]+)",
        r"favorite food is ([^\.\!\?]+)",
        r"pet is a ([^\.\!\?]+)",
        r"allergic to ([^\.\!\?]+)",
        r"birthday is ([^\.\!\?]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return f"{pattern.split(' is ')[0]} is {match.group(1).strip()}"
    return ""


def compute_token_f1(reference: str, prediction: str) -> float:
    ref_tokens = tokenize(reference)
    pred_tokens = tokenize(prediction)
    ref_count = Counter(ref_tokens)
    pred_count = Counter(pred_tokens)
    overlap = sum(min(ref_count[t], pred_count[t]) for t in ref_count)
    if not ref_tokens or not pred_tokens:
        return 0.0
    precision = overlap / sum(pred_count.values())
    recall = overlap / sum(ref_count.values())
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def evaluate_dialogue(dialogue: Dialogue, strategy: MemoryStrategy) -> Dict[str, Any]:
    memory = strategy.build_memory(dialogue)
    query = dialogue.turns[dialogue.query_turn].text
    response = generate_response(memory, query)

    accuracy = int(dialogue.required_fact.lower() in response.lower())
    f1 = compute_token_f1(dialogue.ground_truth_answer, response)
    memory_contains_fact = int(dialogue.required_fact.lower() in " ".join(memory).lower())
    tokens_in_memory = sum(len(tokenize(m)) for m in memory)
    retrieval_hit = None
    if isinstance(strategy, RetrievalMemory):
        retrieval_hit = int(any(dialogue.required_fact.lower() in r.lower() for r in strategy.note_memory()))
    return {
        "dialogue_id": dialogue.dialogue_id,
        "method": strategy.name,
        "response": response,
        "accuracy": accuracy,
        "token_f1": f1,
        "memory_contains_fact": memory_contains_fact,
        "memory_tokens": tokens_in_memory,
        "retrieval_hit": retrieval_hit,
        "memory": memory,
    }


def run_experiments(dialogues: List[Dialogue]) -> List[Dict[str, Any]]:
    strategies: List[MemoryStrategy] = [
        SlidingWindowMemory(window_size=6),
        SummarizationMemory(summary_every=4),
        RetrievalMemory(top_k=4),
    ]
    records: List[Dict[str, Any]] = []
    for dialogue in dialogues:
        for strategy in strategies:
            record = evaluate_dialogue(dialogue, strategy)
            records.append(record)
    return records


def visualize_results(records: List[Dict[str, Any]]) -> None:
    per_method: Dict[str, Dict[str, float]] = {}
    for record in records:
        method = record["method"]
        per_method.setdefault(method, {"accuracy": [], "token_f1": [], "memory_contains_fact": [], "memory_tokens": []})
        per_method[method]["accuracy"].append(record["accuracy"])
        per_method[method]["token_f1"].append(record["token_f1"])
        per_method[method]["memory_contains_fact"].append(record["memory_contains_fact"])
        per_method[method]["memory_tokens"].append(record["memory_tokens"])

    lines = ["method,accuracy,token_f1,memory_contains_fact,memory_tokens"]
    for method, metrics in per_method.items():
        avg_accuracy = sum(metrics["accuracy"]) / len(metrics["accuracy"])
        avg_f1 = sum(metrics["token_f1"]) / len(metrics["token_f1"])
        avg_contains = sum(metrics["memory_contains_fact"]) / len(metrics["memory_contains_fact"])
        avg_tokens = sum(metrics["memory_tokens"]) / len(metrics["memory_tokens"])
        lines.append(f"{method},{avg_accuracy:.3f},{avg_f1:.3f},{avg_contains:.3f},{avg_tokens:.1f}")

    with open("metric_summary.csv", "w") as f:
        f.write("\n".join(lines))


def save_results(records: List[Dict[str, Any]], dialogues: List[Dialogue]) -> None:
    fieldnames = [
        "dialogue_id",
        "method",
        "response",
        "accuracy",
        "token_f1",
        "memory_contains_fact",
        "memory_tokens",
        "retrieval_hit",
    ]
    with open("memory_results.csv", "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            record_copy = {key: record.get(key, "") for key in fieldnames}
            writer.writerow(record_copy)
    examples = []
    for dialogue in dialogues[:3]:
        examples.append({
            "dialogue_id": dialogue.dialogue_id,
            "turns": [{"speaker": t.speaker, "text": t.text} for t in dialogue.turns],
            "query_turn": dialogue.query_turn,
            "required_fact": dialogue.required_fact,
            "ground_truth": dialogue.ground_truth_answer,
        })
    with open("sample_dialogues.json", "w") as f:
        json.dump(examples, f, indent=2)


def main():
    dialogues = generate_synthetic_dialogues(num_dialogues=25)
    records = run_experiments(dialogues)
    visualize_results(records)
    save_results(records, dialogues)
    print("Metric summary (averages):")
    per_method: Dict[str, Dict[str, float]] = {}
    for record in records:
        method = record["method"]
        per_method.setdefault(method, {"accuracy": [], "token_f1": [], "memory_contains_fact": []})
        per_method[method]["accuracy"].append(record["accuracy"])
        per_method[method]["token_f1"].append(record["token_f1"])
        per_method[method]["memory_contains_fact"].append(record["memory_contains_fact"])

    for method, metrics in per_method.items():
        avg_accuracy = sum(metrics["accuracy"]) / len(metrics["accuracy"])
        avg_f1 = sum(metrics["token_f1"]) / len(metrics["token_f1"])
        avg_contains = sum(metrics["memory_contains_fact"]) / len(metrics["memory_contains_fact"])
        print(f"{method}: accuracy={avg_accuracy:.3f}, token_f1={avg_f1:.3f}, memory_contains_fact={avg_contains:.3f}")

    print("\nSample outputs:\n")
    seen_methods = set()
    for record in records:
        if record["method"] in seen_methods:
            continue
        seen_methods.add(record["method"])
        print(f"Method: {record['method']}")
        print(f"Memory snippet: {record['memory'][:3]}")
        print(f"Response: {record['response']}")
        print("---")


if __name__ == "__main__":
    main()
