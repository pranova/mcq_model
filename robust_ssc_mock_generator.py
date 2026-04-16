import argparse
import json
import math
import random
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple


@dataclass
class QuestionItem:
    section: str
    question: str
    options: Dict[str, str]
    answer: str


POLITY_BANK: List[Tuple[str, str, List[str]]] = [
    (
        "Which Article of the Indian Constitution guarantees Equality before Law?",
        "Article 14",
        ["Article 19", "Article 21", "Article 32"],
    ),
    (
        "Who is known as the Father of the Indian Constitution?",
        "Dr. B. R. Ambedkar",
        ["Mahatma Gandhi", "Jawaharlal Nehru", "Sardar Vallabhbhai Patel"],
    ),
    (
        "The Directive Principles of State Policy are borrowed from the Constitution of which country?",
        "Ireland",
        ["USA", "Canada", "Australia"],
    ),
    (
        "How many Fundamental Rights are currently provided in India?",
        "Six",
        ["Seven", "Eight", "Five"],
    ),
    (
        "Which schedule of the Indian Constitution contains the Anti-Defection Law?",
        "Tenth Schedule",
        ["Ninth Schedule", "Seventh Schedule", "Eleventh Schedule"],
    ),
    (
        "The Rajya Sabha is a:",
        "Permanent House",
        ["Temporary House", "Judicial House", "Executive House"],
    ),
    (
        "Which constitutional amendment reduced the voting age from 21 to 18 years?",
        "61st Amendment",
        ["42nd Amendment", "44th Amendment", "73rd Amendment"],
    ),
    (
        "Who appoints the Chief Election Commissioner of India?",
        "President of India",
        ["Prime Minister", "Chief Justice of India", "Lok Sabha Speaker"],
    ),
    (
        "The Constitution of India came into effect on:",
        "26 January 1950",
        ["15 August 1947", "26 November 1949", "2 October 1950"],
    ),
    (
        "Article 21 of the Constitution deals with:",
        "Protection of life and personal liberty",
        ["Freedom of religion", "Right to equality", "Cultural rights"],
    ),
]


ENGLISH_BANK: List[Tuple[str, str, List[str]]] = [
    (
        "Fill in the blank: She is good ___ Mathematics.",
        "at",
        ["in", "on", "for"],
    ),
    (
        "Fill in the blank: We are looking forward ___ meeting you.",
        "to",
        ["for", "at", "on"],
    ),
    (
        "Fill in the blank: He has been working here ___ 2019.",
        "since",
        ["for", "from", "by"],
    ),
    (
        "Fill in the blank: I have known him ___ five years.",
        "for",
        ["since", "from", "at"],
    ),
    (
        "Choose the correctly spelled word.",
        "Accommodate",
        ["Acommodate", "Accomodate", "Acomodate"],
    ),
    (
        "Choose the antonym of 'expand'.",
        "Contract",
        ["Develop", "Increase", "Enhance"],
    ),
    (
        "Choose the synonym of 'brief'.",
        "Short",
        ["Lengthy", "Extended", "Detailed"],
    ),
    (
        "Fill in the blank: The train arrived ___ time.",
        "on",
        ["at", "in", "by"],
    ),
]


def shuffled_options(correct: str, distractors: List[str], rng: random.Random) -> Tuple[Dict[str, str], str]:
    labels = ["A", "B", "C", "D"]
    uniq: List[str] = []
    seen = set()
    for x in [correct] + distractors:
        if x not in seen:
            uniq.append(x)
            seen.add(x)
    while len(uniq) < 4:
        filler = str(int(correct) + rng.randint(2, 25)) if correct.isdigit() else f"{correct} ({len(uniq)})"
        if filler not in seen:
            uniq.append(filler)
            seen.add(filler)
    values = uniq[:4]
    rng.shuffle(values)
    options = {labels[i]: values[i] for i in range(4)}
    answer = labels[values.index(correct)]
    return options, answer


def gen_quant(rng: random.Random) -> QuestionItem:
    t = rng.choice(["percent", "ratio", "profit_loss", "average"])

    if t == "percent":
        p = rng.choice([5, 10, 12, 15, 20, 25, 40, 50])
        factor = 100 // math.gcd(100, p)
        x = factor * rng.randint(10, 80)
        y = (p * x) // 100
        q = f"If {p}% of a number is {y}, then the number is:"
        correct = str(x)
        d = [str(x + 10), str(max(1, x - 10)), str(x + 20)]
    elif t == "ratio":
        a = rng.randint(2, 8)
        b = rng.randint(2, 8)
        k = rng.randint(6, 20)
        total = (a + b) * k
        first = a * k
        q = f"The ratio of two numbers is {a}:{b} and their sum is {total}. The first number is:"
        correct = str(first)
        d = [str(total - first), str(first + k), str(max(1, first - k))]
    elif t == "profit_loss":
        cp = rng.randint(10, 60) * 10
        pct = rng.choice([5, 10, 12, 15, 20, 25])
        sp = (cp * (100 + pct)) / 100.0
        if abs(sp - round(sp)) < 1e-9:
            sp_text = str(int(round(sp)))
        else:
            sp_text = f"{sp:.2f}".rstrip("0").rstrip(".")
        q = f"An article is bought for Rs. {cp} and sold at a profit of {pct}%. The selling price is:"
        correct = sp_text
        d1 = str(cp)
        d2 = f"{(cp * (100 - pct) / 100.0):.2f}".rstrip("0").rstrip(".")
        d3_num = float(sp_text) + rng.choice([5, 10, 15])
        d3 = f"{d3_num:.2f}".rstrip("0").rstrip(".")
        d = [d1, d2, d3]
    else:
        a = rng.randint(10, 40)
        b = rng.randint(10, 40)
        c = rng.randint(10, 40)
        d4 = rng.randint(10, 40)
        avg = (a + b + c + d4) // 4
        total = avg * 4
        missing = total - (a + b + c)
        q = f"The average of four numbers is {avg}. If three numbers are {a}, {b}, and {c}, the fourth number is:"
        correct = str(missing)
        d = [str(missing + 2), str(max(1, missing - 2)), str(avg)]

    options, ans = shuffled_options(correct, d, rng)
    return QuestionItem(section="quant", question=q, options=options, answer=ans)


def gen_reasoning(rng: random.Random) -> QuestionItem:
    t = rng.choice(["series", "alphabet", "analogy"])

    if t == "series":
        start = rng.randint(2, 20)
        step = rng.randint(2, 8)
        seq = [start + i * step for i in range(4)]
        nxt = seq[-1] + step
        q = f"Find the next term in the series: {seq[0]}, {seq[1]}, {seq[2]}, {seq[3]}, ?"
        correct = str(nxt)
        d = [str(nxt + 1), str(max(1, nxt - 1)), str(nxt + step)]
    elif t == "alphabet":
        words = [
            ("CAT", "DBU"),
            ("DOG", "EPH"),
            ("FAN", "GBO"),
            ("HAT", "IBU"),
        ]
        w, coded = rng.choice(words)
        q = f"In a certain code language, {w} is written as {coded}. How is DOG written in that code?"
        correct = "EPH"
        d = ["DPI", "EOH", "FQH"]
    else:
        pairs = [
            ("Book", "Read", "Food", "Eat"),
            ("Pen", "Write", "Knife", "Cut"),
            ("Doctor", "Hospital", "Teacher", "School"),
            ("Bird", "Fly", "Fish", "Swim"),
        ]
        a, b, c, corr = rng.choice(pairs)
        q = f"{a} : {b} :: {c} : ?"
        correct = corr
        d = ["Talk", "Think", "Run"]

    options, ans = shuffled_options(correct, d, rng)
    return QuestionItem(section="reasoning", question=q, options=options, answer=ans)


def gen_bank_item(section: str, bank: List[Tuple[str, str, List[str]]], idx: int, rng: random.Random) -> QuestionItem:
    q, correct, d = bank[idx % len(bank)]
    options, ans = shuffled_options(correct, d, rng)
    return QuestionItem(section=section, question=q, options=options, answer=ans)


def parse_mix(mix: str, total: int) -> Dict[str, int]:
    if not mix:
        base = {"quant": 0, "reasoning": 0, "english": 0, "polity": 0}
        order = ["quant", "reasoning", "english", "polity"]
        for i in range(total):
            base[order[i % len(order)]] += 1
        return base

    out = {"quant": 0, "reasoning": 0, "english": 0, "polity": 0}
    used = 0
    for part in mix.split(","):
        k, v = part.strip().split(":")
        k = k.strip().lower()
        v_int = int(v.strip())
        if k not in out:
            raise ValueError(f"Unknown section in mix: {k}")
        out[k] = v_int
        used += v_int
    if used != total:
        raise ValueError(f"Mix total ({used}) must equal count ({total}).")
    return out


def generate_mock(count: int, mix: str, seed: int) -> List[QuestionItem]:
    rng = random.Random(seed)
    dist = parse_mix(mix, count)
    items: List[QuestionItem] = []

    for _ in range(dist["quant"]):
        items.append(gen_quant(rng))
    for _ in range(dist["reasoning"]):
        items.append(gen_reasoning(rng))
    for i in range(dist["english"]):
        items.append(gen_bank_item("english", ENGLISH_BANK, i, rng))
    for i in range(dist["polity"]):
        items.append(gen_bank_item("polity", POLITY_BANK, i, rng))

    rng.shuffle(items)
    return items


def print_text(items: List[QuestionItem]) -> None:
    for i, q in enumerate(items, 1):
        print(f"Q{i}. [{q.section.upper()}] {q.question}")
        print(f"A) {q.options['A']}")
        print(f"B) {q.options['B']}")
        print(f"C) {q.options['C']}")
        print(f"D) {q.options['D']}")
        print(f"Ans: {q.answer}")
        print("")


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic factual SSC mock test generator.")
    parser.add_argument("--count", type=int, default=20, help="Total number of questions (e.g., 10/15/20).")
    parser.add_argument(
        "--mix",
        type=str,
        default="",
        help="Section mix, e.g. quant:6,reasoning:6,english:4,polity:4",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    if args.count <= 0:
        raise ValueError("count must be > 0")

    items = generate_mock(args.count, args.mix, args.seed)
    print_text(items)

    if args.json_out:
        payload = [asdict(x) for x in items]
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=True)
        print(f"Saved JSON to: {args.json_out}")


if __name__ == "__main__":
    main()
