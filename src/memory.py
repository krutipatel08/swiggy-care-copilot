"""Session memory for the care agent: conversation buffer, key facts and vector memory.

Key facts are what the customer says about themselves in this conversation. They are kept apart
from order records, so a customer who says "I am from Pune" keeps that city even when the order
they mention was delivered in another city.
"""

import re

from src.rag import cosine_sim, validate_k
from src.text import embed_texts

MAX_CONTEXT_TOKENS = 150
USER, AI = "user", "AI"
ORDER_ID_PATTERN = re.compile(r"\bORD\d{6}\b")
NAME_PATTERN = re.compile(r"(?i:\b(?:my name is|i am|i'm|this is)\s+)([A-Z][a-zA-Z'-]+(?: [A-Z][a-zA-Z'-]+)?)")
CITY_PATTERN = re.compile(r"(?i:\b(?:i am|i'm)\b[^.?!]*?\bfrom\s+|\bi live in\s+|\bi am based in\s+|\bi'm based in\s+)"
                          r"([A-Z][a-zA-Z]+(?: [A-Z][a-zA-Z]+)?)")
NOT_NAMES = {"Not", "So", "Very", "Still", "Really", "Just", "Waiting", "Gold", "Silver", "Basic", "Unable",
             "Sorry", "Here", "From", "Your", "The", "A", "An", "Also", "Hungry", "Upset", "Angry"}


def count_tokens(text):
    """Approximate tokens as whitespace-separated words."""
    return len(str(text).split())


def extract_facts(text):
    """Name, city and most recent format-valid order ID stated in a user message (missing keys omitted)."""
    facts = {}
    if not isinstance(text, str):
        return facts
    name = NAME_PATTERN.search(text)
    if name and name.group(1).split()[0] not in NOT_NAMES:
        facts["customer_name"] = name.group(1)
    city = CITY_PATTERN.search(text)
    if city:
        facts["customer_city"] = city.group(1)
    orders = ORDER_ID_PATTERN.findall(text)
    if orders:
        facts["last_order_id"] = orders[-1]
    return facts


class Memory:
    """Conversation buffer, persistent key facts and per-turn vector memory for one session."""

    def __init__(self, max_context_tokens=MAX_CONTEXT_TOKENS):
        self.max_context_tokens = max_context_tokens
        self.buffer = []
        self.facts = {}
        self.vectors = []
        self.turn = 0

    def add_user(self, text, remember_order=True):
        """Store a user message, update key facts and add its embedding to vector memory."""
        self.turn += 1
        text = str(text)
        self.buffer.append({"turn": self.turn, "role": USER, "text": text})
        facts = extract_facts(text)
        if not remember_order:
            facts.pop("last_order_id", None)
        self.facts.update(facts)
        if text.strip():
            self.vectors.append({"turn": self.turn, "text": text, "embedding": embed_texts([text])[0]})
        return self.turn

    def add_ai(self, text):
        """Store the agent response under the current turn number."""
        self.buffer.append({"turn": self.turn, "role": AI, "text": str(text)})

    def fact(self, key, default=None):
        return self.facts.get(key, default)

    def recall(self, query, k=2):
        """The k earlier user turns most similar to query, highest cosine similarity first.

        The latest stored user turn is skipped when its text equals the query, so a query never
        recalls itself. Returns [] for an empty query or empty memory.
        """
        k = validate_k(k)
        if not isinstance(query, str) or not query.strip() or not self.vectors:
            return []
        candidates = self.vectors
        if candidates[-1]["text"].strip() == query.strip():
            candidates = candidates[:-1]
        vector = embed_texts([query])[0]
        scored = [{"turn": v["turn"], "text": v["text"], "similarity": cosine_sim(vector, v["embedding"])}
                  for v in candidates]
        scored.sort(key=lambda item: (-item["similarity"], item["turn"]))
        return scored[:k]

    def _window(self):
        kept, total = [], 0
        for index in range(len(self.buffer) - 1, -1, -1):
            tokens = count_tokens(self.buffer[index]["text"])
            if total + tokens > self.max_context_tokens:
                break
            kept.append(index)
            total += tokens
        return sorted(kept), total

    def history_for_prompt(self):
        """Most recent messages, oldest first, whose combined word count fits max_context_tokens."""
        kept, _ = self._window()
        return [{"turn": self.buffer[i]["turn"], "role": self.buffer[i]["role"], "content": self.buffer[i]["text"]}
                for i in kept]

    def prompt_tokens(self):
        return self._window()[1]

    def excluded(self):
        """(turn, role) of messages left out of the prompt-visible history, oldest first."""
        kept = set(self._window()[0])
        return [(m["turn"], m["role"]) for i, m in enumerate(self.buffer) if i not in kept]

    def excluded_turns(self):
        """Turn numbers with at least one message outside the prompt-visible history."""
        return sorted({turn for turn, _ in self.excluded()})
