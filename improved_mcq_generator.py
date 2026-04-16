import argparse
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_MODEL_DEFAULT = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


@dataclass
class MCQ:
    question: str
    options: Dict[str, str]
    answer: str
    score: float
    source: str


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def parse_mcqs(text: str) -> List[Tuple[str, Dict[str, str], str]]:
    lines = [ln.rstrip() for ln in text.splitlines()]
    blocks: List[List[str]] = []
    current: List[str] = []

    for ln in lines:
        if re.match(r"^\s*(Q(?:uestion)?\s*\d*[:.)-])", ln, flags=re.I):
            if current:
                blocks.append(current)
            current = [ln]
        elif current:
            current.append(ln)
    if current:
        blocks.append(current)

    parsed: List[Tuple[str, Dict[str, str], str]] = []
    for blk in blocks:
        joined = "\n".join(blk)
        q_match = re.search(r"^\s*Q(?:uestion)?\s*\d*[:.)-]\s*(.+)$", blk[0], flags=re.I)
        question = q_match.group(1).strip() if q_match else blk[0].strip()

        options: Dict[str, str] = {}
        for ln in blk:
            m = re.match(r"^\s*([ABCD])\s*[\).:-]\s*(.+)$", ln, flags=re.I)
            if m:
                options[m.group(1).upper()] = m.group(2).strip()

        if len(options) < 4:
            for m in re.finditer(r"\(([a-dA-D])\)\s*([^()]+?)(?=\s*\([a-dA-D]\)|$)", joined):
                options[m.group(1).upper()] = m.group(2).strip()

        ans_match = re.search(r"\b(?:Ans|Answer)\s*[:.)-]?\s*([ABCD])\b", joined, flags=re.I)
        answer = ans_match.group(1).upper() if ans_match else ""

        if question:
            parsed.append((question, options, answer))

    return parsed


def mcq_score(question: str, options: Dict[str, str], answer: str) -> float:
    score = 0.0
    q = normalize(question)
    bad_patterns = [
        "for the above answer",
        "the correct answer is",
        "response:",
        "choose the correct option: choose the correct option",
    ]

    if len(q) >= 25:
        score += 2.0
    if "?" in q:
        score += 1.0
    if len(options) == 4:
        score += 4.0

    opt_texts = [normalize(v) for _, v in sorted(options.items())]
    if len(set(t.lower() for t in opt_texts)) == 4:
        score += 2.0

    if answer in options:
        score += 2.0

    short_or_bad = 0
    for t in opt_texts:
        if len(t) < 2 or t.upper() in {"A", "B", "C", "D"}:
            short_or_bad += 1
    score -= short_or_bad * 1.5

    low = (q + " " + " ".join(opt_texts)).lower()
    for pat in bad_patterns:
        if pat in low:
            score -= 2.0
    if "explanation:" in low:
        score -= 1.0

    return score


def chat_prompt(topic: str, count: int, level: str) -> str:
    return (
        f"Generate exactly {count} high-quality {level}-level MCQs on {topic}. "
        "Return only MCQs in this exact format with no explanation:\n"
        "Q: <question>\n"
        "A) <option>\n"
        "B) <option>\n"
        "C) <option>\n"
        "D) <option>\n"
        "Ans: <A/B/C/D>\n"
        "Ensure each question has exactly one correct answer."
    )


def generate_raw(
    model,
    tokenizer,
    prompt: str,
    device: str,
    max_new_tokens: int,
    instruction_mode: bool,
    do_sample: bool,
) -> str:
    if instruction_mode:
        text = f"### Instruction:\n{prompt}\n\n### Response:\n"
    else:
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        if do_sample:
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.65,
                top_p=0.9,
                repetition_penalty=1.12,
                pad_token_id=tokenizer.eos_token_id,
            )
        else:
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.05,
                pad_token_id=tokenizer.eos_token_id,
            )
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)


def collect_candidates(
    model,
    tokenizer,
    topic: str,
    count: int,
    level: str,
    source: str,
    samples: int,
    device: str,
    instruction_mode: bool,
    do_sample: bool,
) -> List[MCQ]:
    if instruction_mode:
        prompt = f"Generate one {level}-level MCQ on {topic}. Use strict format Q/A/B/C/D/Ans."
    else:
        prompt = chat_prompt(topic, count, level)
    out: List[MCQ] = []
    seen = set()

    for _ in range(samples):
        raw = generate_raw(
            model,
            tokenizer,
            prompt,
            device,
            max_new_tokens=max(180, count * 80),
            instruction_mode=instruction_mode,
            do_sample=do_sample,
        )
        for q, options, ans in parse_mcqs(raw):
            key = normalize(q).lower()
            if key in seen:
                continue
            seen.add(key)
            score = mcq_score(q, options, ans)
            out.append(MCQ(q, options, ans, score, source))

    out.sort(key=lambda x: x.score, reverse=True)
    return out


def load_base_model(model_name: str, device: str):
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    model.eval()
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description="Improved MCQ generation with quality gating.")
    parser.add_argument("--topic", required=True)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--level", default="SSC")
    parser.add_argument("--adapter-path", default="./repaired_adapter_v2")
    parser.add_argument("--base-model", default=BASE_MODEL_DEFAULT)
    parser.add_argument("--adapter-samples", type=int, default=3)
    parser.add_argument("--base-samples", type=int, default=2)
    parser.add_argument("--min-score", type=float, default=4.5)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    final: List[MCQ] = []

    base_for_adapter = None
    tok_for_adapter = None
    adapter_model = None
    try:
        base_for_adapter, tok_for_adapter = load_base_model(args.base_model, device)
        adapter_model = PeftModel.from_pretrained(base_for_adapter, args.adapter_path).to(device)
        adapter_model.eval()
        cand = collect_candidates(
            adapter_model,
            tok_for_adapter,
            args.topic,
            args.count,
            args.level,
            source="adapter",
            samples=args.adapter_samples,
            device=device,
            instruction_mode=True,
            do_sample=False,
        )
        final.extend([c for c in cand if c.score >= args.min_score][: args.count])
    except Exception as exc:
        print(f"[warn] Adapter generation failed: {exc}")
    finally:
        del adapter_model
        del base_for_adapter
        del tok_for_adapter
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if len(final) < args.count:
        need = args.count - len(final)
        try:
            base_model, base_tok = load_base_model(args.base_model, device)
            base_cand = collect_candidates(
                base_model,
                base_tok,
                args.topic,
                args.count,
                args.level,
                source="base",
                samples=args.base_samples,
                device=device,
                instruction_mode=False,
                do_sample=True,
            )
            for c in base_cand:
                if len(final) >= args.count:
                    break
                if c.score >= args.min_score:
                    final.append(c)
            if len(final) < args.count:
                for c in base_cand:
                    if len(final) >= args.count:
                        break
                    final.append(c)
        except Exception as exc:
            print(f"[warn] Base fallback generation failed: {exc}")
        finally:
            if "base_model" in locals():
                del base_model
            if "base_tok" in locals():
                del base_tok
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    final = final[: args.count]

    if not final:
        print("[warn] No MCQs could be produced. Try lowering --min-score or increasing --adapter-samples/--base-samples.")
        return

    for i, mcq in enumerate(final, 1):
        print(f"Q{i}: {normalize(mcq.question)}")
        print(f"A) {mcq.options.get('A', '')}")
        print(f"B) {mcq.options.get('B', '')}")
        print(f"C) {mcq.options.get('C', '')}")
        print(f"D) {mcq.options.get('D', '')}")
        print(f"Ans: {mcq.answer if mcq.answer else 'N/A'}")
        print(f"[meta] score={mcq.score:.2f}, source={mcq.source}")
        print("")


if __name__ == "__main__":
    main()
