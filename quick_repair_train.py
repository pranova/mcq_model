import argparse
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments


BASE_MODEL_DEFAULT = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def format_mcq(q: str, options: List[str], ans_idx: int) -> str:
    labels = ["A", "B", "C", "D"]
    lines = [f"Q: {q}"]
    for i, opt in enumerate(options):
        lines.append(f"{labels[i]}) {opt}")
    lines.append(f"Ans: {labels[ans_idx]}")
    return "\n".join(lines)


def shuffle_options(correct: str, distractors: List[str]) -> Tuple[List[str], int]:
    opts = [correct] + distractors[:3]
    random.shuffle(opts)
    return opts, opts.index(correct)


def build_quant_examples(n: int) -> List[Dict[str, str]]:
    out = []
    for _ in range(n):
        kind = random.choice(["percent", "ratio", "average"])
        if kind == "percent":
            p = random.choice([5, 10, 12, 15, 20, 25, 40, 50])
            x = random.randint(8, 80) * 5
            y = (p * x) // 100
            q = f"If {p}% of a number is {y}, what is the number?"
            correct = str(x)
            distractors = [str(x + random.choice([-40, -20, 20, 40])), str(x + 10), str(max(1, x - 10))]
        elif kind == "ratio":
            a = random.randint(2, 9)
            b = random.randint(2, 9)
            total = (a + b) * random.randint(6, 15)
            part_a = total * a // (a + b)
            q = f"The ratio of two numbers is {a}:{b} and their sum is {total}. Find the first number."
            correct = str(part_a)
            distractors = [str(total - part_a), str(part_a + random.randint(2, 10)), str(max(1, part_a - random.randint(2, 10)))]
        else:
            nums = [random.randint(10, 80) for _ in range(4)]
            avg = sum(nums) // 4
            q = f"The average of four numbers is {avg}. If three numbers are {nums[0]}, {nums[1]}, and {nums[2]}, find the fourth number."
            fourth = 4 * avg - (nums[0] + nums[1] + nums[2])
            correct = str(fourth)
            distractors = [str(fourth + 4), str(max(1, fourth - 4)), str(avg)]

        opts, ans_idx = shuffle_options(correct, distractors)
        response = format_mcq(q, opts, ans_idx)
        out.append(
            {
                "instruction": "Generate one SSC-level MCQ on Quantitative Aptitude. Use strict format Q/A/B/C/D/Ans.",
                "response": response,
            }
        )
    return out


def build_reasoning_examples(n: int) -> List[Dict[str, str]]:
    out = []
    for _ in range(n):
        start = random.randint(2, 20)
        step = random.randint(2, 7)
        seq = [start + i * step for i in range(4)]
        nxt = seq[-1] + step
        q = f"Find the next number in the series: {seq[0]}, {seq[1]}, {seq[2]}, {seq[3]}, ?"
        correct = str(nxt)
        distractors = [str(nxt + 1), str(max(1, nxt - 1)), str(nxt + step)]
        opts, ans_idx = shuffle_options(correct, distractors)
        response = format_mcq(q, opts, ans_idx)
        out.append(
            {
                "instruction": "Generate one SSC-level MCQ on Logical Reasoning (number series). Use strict format Q/A/B/C/D/Ans.",
                "response": response,
            }
        )
    return out


def build_english_examples(n: int) -> List[Dict[str, str]]:
    bank = [
        ("She is good ___ mathematics.", "at", ["in", "on", "for"]),
        ("He insisted ___ paying the bill.", "on", ["at", "to", "for"]),
        ("We are looking forward ___ meeting you.", "to", ["for", "at", "on"]),
        ("He has been working here ___ 2018.", "since", ["for", "from", "by"]),
        ("I have known him ___ five years.", "for", ["since", "from", "by"]),
        ("The train arrived ___ time.", "on", ["in", "at", "by"]),
        ("She is married ___ a doctor.", "to", ["with", "at", "for"]),
        ("He is fond ___ music.", "of", ["on", "in", "for"]),
        ("Please listen ___ me carefully.", "to", ["at", "for", "on"]),
        ("They congratulated him ___ his success.", "on", ["for", "at", "to"]),
    ]
    out = []
    for i in range(n):
        s, correct, dist = bank[i % len(bank)]
        opts, ans_idx = shuffle_options(correct, dist)
        q = f"Choose the correct preposition to fill the blank: {s}"
        response = format_mcq(q, opts, ans_idx)
        out.append(
            {
                "instruction": "Generate one SSC-level English Grammar MCQ (fill in the blank). Use strict format Q/A/B/C/D/Ans.",
                "response": response,
            }
        )
    return out


def build_gk_examples() -> List[Dict[str, str]]:
    facts = [
        ("Who is known as the Father of the Indian Constitution?", ["B. R. Ambedkar", "Mahatma Gandhi", "Jawaharlal Nehru", "Sardar Patel"], 0),
        ("How many Fundamental Rights are currently guaranteed by the Indian Constitution?", ["6", "7", "5", "8"], 0),
        ("The Rajya Sabha is the ____ house of the Indian Parliament.", ["Upper", "Lower", "People's", "Judicial"], 0),
        ("Which Article deals with the Right to Equality?", ["Article 14", "Article 19", "Article 21", "Article 32"], 0),
        ("Who appoints the Chief Election Commissioner of India?", ["President of India", "Prime Minister", "Chief Justice of India", "Parliament"], 0),
        ("The Constitution of India came into force on:", ["26 January 1950", "15 August 1947", "26 November 1949", "2 October 1950"], 0),
        ("What is the capital of India?", ["New Delhi", "Mumbai", "Kolkata", "Chennai"], 0),
        ("Which is the largest state of India by area?", ["Rajasthan", "Madhya Pradesh", "Maharashtra", "Uttar Pradesh"], 0),
    ]
    out = []
    for q, opts, ans_idx in facts:
        response = format_mcq(q, opts, ans_idx)
        out.append(
            {
                "instruction": "Generate one SSC-level General Knowledge/Polity MCQ. Use strict format Q/A/B/C/D/Ans.",
                "response": response,
            }
        )
    return out


def build_training_rows(total: int) -> List[Dict[str, str]]:
    quant_n = max(60, total // 2)
    reasoning_n = max(40, total // 3)
    english_n = max(30, total // 6)

    rows = []
    rows.extend(build_quant_examples(quant_n))
    rows.extend(build_reasoning_examples(reasoning_n))
    rows.extend(build_english_examples(english_n))
    rows.extend(build_gk_examples())
    random.shuffle(rows)
    return rows


class SFTDataset(Dataset):
    def __init__(self, rows: List[Dict[str, str]], tokenizer, max_len: int = 256):
        self.items = []
        for r in rows:
            prompt = f"### Instruction:\n{r['instruction']}\n\n### Response:\n"
            full = prompt + r["response"] + tokenizer.eos_token

            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]

            if len(prompt_ids) >= len(full_ids):
                continue

            labels = full_ids[:]
            for i in range(min(len(prompt_ids), len(labels))):
                labels[i] = -100
            self.items.append({"input_ids": full_ids, "labels": labels})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


@dataclass
class Collator:
    tokenizer: any

    def __call__(self, batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids = []
        attention_mask = []
        labels = []
        pad = self.tokenizer.pad_token_id
        for x in batch:
            l = len(x["input_ids"])
            pad_len = max_len - l
            input_ids.append(x["input_ids"] + [pad] * pad_len)
            attention_mask.append([1] * l + [0] * pad_len)
            labels.append(x["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def main():
    parser = argparse.ArgumentParser(description="Quick repair LoRA fine-tune for MCQ format quality.")
    parser.add_argument("--base-model", default=BASE_MODEL_DEFAULT)
    parser.add_argument("--output-dir", default="./repaired_adapter")
    parser.add_argument("--samples", type=int, default=240)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    rows = build_training_rows(args.samples)
    dataset = SFTDataset(rows, tokenizer, max_len=256)
    print(f"Training rows: {len(dataset)}")

    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype)
    model.config.use_cache = False

    peft_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"],
    )
    model = get_peft_model(model, peft_cfg)
    model.gradient_checkpointing_enable()

    train_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        logging_steps=10,
        save_steps=100,
        save_total_limit=2,
        fp16=(device == "cuda"),
        gradient_checkpointing=True,
        report_to=[],
        remove_unused_columns=False,
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=dataset,
        data_collator=Collator(tokenizer),
    )
    trainer.train()

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved repaired adapter to: {args.output_dir}")


if __name__ == "__main__":
    main()
