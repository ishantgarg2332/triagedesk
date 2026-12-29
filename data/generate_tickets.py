"""Create practice support tickets.

    python data/generate_tickets.py            -> data/tickets.csv
    python data/generate_tickets.py --shift    -> data/tickets_shifted.csv

The --shift batch has more bugs and more urgent tickets. It stands in for
"what production looks like three months later" in the drift exercise.
"""
import argparse
import csv
import random
from pathlib import Path

HERE = Path(__file__).parent
CATEGORIES = ["billing", "bug", "feature_request", "account", "how_to"]
PRIORITIES = ["low", "medium", "high"]

FEATURES = ["invoices", "the dashboard", "reports", "the mobile app", "exports",
            "notifications", "search", "the calendar", "file uploads", "the API"]

# {f} is replaced by a random feature.
TEMPLATES = {
    "billing": [
        "I was charged twice this month for {f}",
        "Please refund my last payment, I stopped using {f}",
        "My card was declined but the money left my account",
        "The amount on my bill is higher than the plan I chose",
        "Can you send a receipt with our tax number on it",
        "Why did the price for {f} go up",
    ],
    "bug": [
        "{f} stopped working after the update",
        "I get an error 500 when I open {f}",
        "{f} keeps crashing on my phone",
        "The page stays blank when I click on {f}",
        "{f} shows the wrong numbers since yesterday",
        "Saving fails with a timeout in {f}",
    ],
    "feature_request": [
        "It would be great if {f} had a dark mode",
        "Please add keyboard shortcuts to {f}",
        "Could you support Slack alerts for {f}",
        "I wish I could schedule {f} every week",
        "Any plans to add bulk editing to {f}",
        "We would love a French version of {f}",
    ],
    "account": [
        "I forgot my password and the reset email never arrives",
        "Please change the email address on my profile",
        "I am locked out after too many login attempts",
        "How do I remove a former colleague from our team",
        "Please delete my account and all my data",
        "My two factor code is not accepted",
    ],
    "how_to": [
        "How do I set up {f}",
        "Where can I find the settings for {f}",
        "What is the best way to share {f} with my team",
        "Is there a guide for {f}",
        "Can you explain what the filters in {f} do",
        "Which file types can I use with {f}",
    ],
}

# Genuinely ambiguous wording: people would disagree about these too.
AMBIGUOUS = [
    ("I cannot see {f}", ["bug", "how_to", "account"]),
    ("Payment page is not loading for {f}", ["billing", "bug"]),
    ("{f} does not let me do what I need", ["bug", "feature_request", "how_to"]),
    ("Please help with {f}", CATEGORIES),
]
OPENERS = ["", "", "Hi, ", "Hello team, ", "Hey, ", "Good morning, "]
CLOSERS = ["", "", " Thanks.", " Please help.", " Any ideas?", " This is for our finance team."]
URGENT = [" This is urgent.", " We are blocked.", " Need this fixed today."]
RELAXED = [" No rush.", " Whenever you have time."]


def make_ticket(rng: random.Random, shift: bool) -> dict:
    weights = [1, 4, 1, 1, 1] if shift else [1, 1, 1, 1, 1]
    if rng.random() < 0.10:
        text, options = rng.choice(AMBIGUOUS)
        category = rng.choice(options)
    else:
        category = rng.choices(CATEGORIES, weights)[0]
        text = rng.choice(TEMPLATES[category])

    priority = rng.choices(PRIORITIES, [1, 2, 6] if shift else [3, 4, 2])[0]
    tone = ""
    if priority == "high" and rng.random() < 0.8:
        tone = rng.choice(URGENT)
    elif priority == "low" and rng.random() < 0.6:
        tone = rng.choice(RELAXED)

    body = text.format(f=rng.choice(FEATURES))
    body = body[0].upper() + body[1:] + "."
    return {"text": rng.choice(OPENERS) + body + tone + rng.choice(CLOSERS),
            "category": category, "priority": priority}


def generate(n: int = 1500, seed: int = 42, shift: bool = False) -> list[dict]:
    """Return n tickets with no repeated text. Same seed, same tickets."""
    rng = random.Random(seed)
    tickets: dict[str, dict] = {}
    while len(tickets) < n:
        ticket = make_ticket(rng, shift)
        # Repeats could land in both train and test and inflate the score.
        tickets.setdefault(ticket["text"], ticket)
    return list(tickets.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1500)
    parser.add_argument("--shift", action="store_true")
    args = parser.parse_args()

    out = HERE / ("tickets_shifted.csv" if args.shift else "tickets.csv")
    rows = generate(args.n, seed=7 if args.shift else 42, shift=args.shift)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "category", "priority"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} tickets to {out}")
