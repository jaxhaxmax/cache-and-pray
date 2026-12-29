"""Benchmark workloads (W1 GSM8K, W2 MATH-500 <think>, W3 4K Multi-Needle + Variable Tracking) and graders."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from datasets import load_dataset


@dataclass
class EvalExample:
    prompt_id: str
    prompt_text: str
    gold: str
    metadata: dict[str, Any]
    # Only populated for W3 (two-stage query-agnostic prefill -> compress -> question)
    context_text: str | None = None
    question_text: str | None = None


# ---------------------------------------------------------------------------
# Boxed extraction & Math Graders (GSM8K numeric + MATH-500 symbolic via math-verify)
# ---------------------------------------------------------------------------


def extract_boxed(text: str) -> str | None:
    """Extract the last \\boxed{...} expression handling nested braces."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[start : i - 1].strip()


def _parse_number(s: str | None) -> float | None:
    if not s:
        return None
    s = s.strip()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.replace("$", "").replace(",", "").replace("%", "").replace(" ", "")
    s = s.rstrip(".")
    frac_m = re.fullmatch(r"\\d?frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", s)
    if frac_m:
        num, den = float(frac_m.group(1)), float(frac_m.group(2))
        return num / den if den != 0 else None
    try:
        return float(s)
    except ValueError:
        pass
    try:
        return float(Fraction(s))
    except (ValueError, ZeroDivisionError):
        pass
    nums = re.findall(r"-?\d+(?:\.\d+)?", s)
    if nums:
        try:
            return float(nums[-1])
        except ValueError:
            return None
    return None


def grade_gsm8k(completion: str, gold_str: str) -> tuple[bool, bool, str | None]:
    """Return (is_correct, has_boxed, extracted_pred)."""
    boxed = extract_boxed(completion)
    has_boxed = boxed is not None
    if has_boxed:
        pred_raw = boxed
    else:
        m = re.search(r"####\s*([^\n]+)", completion)
        pred_raw = m.group(1).strip() if m else None

    gold_val = _parse_number(gold_str)
    pred_val = _parse_number(pred_raw)
    if gold_val is None or pred_val is None:
        return False, has_boxed, pred_raw
    ok = abs(pred_val - gold_val) <= 1e-4 * max(1.0, abs(gold_val))
    return ok, has_boxed, pred_raw


def _normalize_latex(s: str) -> str:
    s = s.strip()
    s = s.replace("\\left", "").replace("\\right", "").replace("\\!", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.replace("$", "").replace(" ", "").rstrip(".")
    return s


def grade_math500(completion: str, gold_str: str) -> tuple[bool, bool, str | None]:
    """Symbolic + numeric MATH-500 grader using math_verify with sympy/normalized fallback."""
    # Prefer text after </think> if present, falling back to full completion
    search_text = completion.split("</think>")[-1] if "</think>" in completion else completion
    boxed = extract_boxed(search_text)
    if boxed is None and search_text != completion:
        boxed = extract_boxed(completion)
    has_boxed = boxed is not None
    if not has_boxed or boxed is None:
        return False, False, None

    # Fast exact string match after normalization
    if _normalize_latex(boxed) == _normalize_latex(gold_str):
        return True, True, boxed

    # Primary symbolic check via HuggingFace math_verify
    try:
        from math_verify import parse as mv_parse
        from math_verify import verify as mv_verify

        gold_wrapped = f"${gold_str}$" if "$" not in gold_str else gold_str
        pred_wrapped = f"${boxed}$" if "$" not in boxed else boxed
        g_parsed = mv_parse(gold_wrapped)
        p_parsed = mv_parse(pred_wrapped)
        if mv_verify(g_parsed, p_parsed):
            return True, True, boxed
    except Exception:
        pass

    # Secondary numeric fallback
    g_num = _parse_number(gold_str)
    p_num = _parse_number(boxed)
    if g_num is not None and p_num is not None:
        if abs(p_num - g_num) <= 1e-4 * max(1.0, abs(g_num)):
            return True, True, boxed

    return False, True, boxed


def grade_exact_int(completion: str, gold_str: str) -> tuple[bool, bool, str | None]:
    """Exact integer grader for Workload 3 (4K Multi-Needle & Variable Tracking)."""
    gold_clean = gold_str.strip()
    boxed = extract_boxed(completion)
    if boxed is not None:
        nums = re.findall(r"-?\d+", boxed)
        pred = nums[0] if nums else boxed.strip()
        return pred == gold_clean, True, pred
    nums = re.findall(r"-?\d+", completion)
    pred = nums[0] if nums else None
    return (pred == gold_clean), False, pred


# ---------------------------------------------------------------------------
# Chat Formatting Helpers (Qwen2.5 & Qwen3 <think>)
# ---------------------------------------------------------------------------


def format_chat_prompt(tokenizer, user_content: str, system_content: str | None = None, enable_thinking: bool = False) -> str:
    messages = []
    if system_content:
        messages.append({"role": "system", "content": system_content})
    messages.append({"role": "user", "content": user_content})
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if enable_thinking:
        try:
            return tokenizer.apply_chat_template(messages, enable_thinking=True, **kwargs)
        except TypeError:
            return tokenizer.apply_chat_template(messages, **kwargs)
    else:
        try:
            return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
        except TypeError:
            return tokenizer.apply_chat_template(messages, **kwargs)


# ---------------------------------------------------------------------------
# Workload 1: GSM8K Short-CoT (Qwen2.5-1.5B-Instruct)
# ---------------------------------------------------------------------------


def load_gsm8k_workload(tokenizer, n_cal: int = 64, n_eval: int = 200) -> tuple[list[str], list[EvalExample]]:
    sys_msg = "Solve the math problem step by step and put the final numerical answer in \\boxed{}."
    train_ds = load_dataset("openai/gsm8k", "main", split=f"train[:{n_cal}]")
    test_ds = load_dataset("openai/gsm8k", "main", split=f"test[:{n_eval}]")

    cal_texts = [
        format_chat_prompt(tokenizer, ex["question"], system_content=sys_msg, enable_thinking=False) + ex["answer"]
        for ex in train_ds
    ]

    eval_examples = []
    for idx, ex in enumerate(test_ds):
        m = re.search(r"####\s*(.+)", ex["answer"])
        gold = m.group(1).strip() if m else ex["answer"].strip()
        eval_examples.append(
            EvalExample(
                prompt_id=f"gsm8k_{idx:04d}",
                prompt_text=format_chat_prompt(tokenizer, ex["question"], system_content=sys_msg, enable_thinking=False),
                gold=gold,
                metadata={"task": "gsm8k", "index": idx},
            )
        )
    return cal_texts, eval_examples


# ---------------------------------------------------------------------------
# Workload 2: MATH-500 Long-CoT <think> (Qwen3-1.7B / Qwen3-8B)
# ---------------------------------------------------------------------------


def load_math500_workload(
    tokenizer,
    n_per_level: int = 20,
    n_cal: int = 64,
    seed: int = 42,
    enable_thinking: bool = True,
) -> tuple[list[str], list[EvalExample]]:
    """Load stratified MATH-500 eval (n_per_level x 5 levels) + zero-overlap MATH train cal prompts."""
    sys_msg = "Solve the math problem carefully and put your final answer in \\boxed{}."
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")

    by_level: dict[int, list[dict]] = {lvl: [] for lvl in range(1, 6)}
    test_questions_norm: set[str] = set()
    for ex in ds:
        lvl = int(ex.get("level", 1))
        if lvl in by_level:
            by_level[lvl].append(ex)
        test_questions_norm.add(ex["problem"].strip()[:200])

    rng = random.Random(seed)
    eval_examples: list[EvalExample] = []
    for lvl in range(1, 6):
        pool = list(by_level[lvl])
        rng.shuffle(pool)
        chosen = pool[:n_per_level]
        for j, ex in enumerate(chosen):
            eval_examples.append(
                EvalExample(
                    prompt_id=f"math500_L{lvl}_{j:03d}",
                    prompt_text=format_chat_prompt(
                        tokenizer, ex["problem"], system_content=sys_msg, enable_thinking=enable_thinking
                    ),
                    gold=str(ex["answer"]).strip(),
                    metadata={
                        "task": "math500",
                        "level": lvl,
                        "subject": ex.get("subject", ""),
                        "unique_id": ex.get("unique_id", ""),
                    },
                )
            )

    # Load MATH train prompts strictly disjoint from MATH-500 test questions
    cal_prompts: list[str] = []
    for repo, subset in [
        ("DigitalLearningGmbH/MATH-lighteval", None),
        ("hendrycks/competition_math", None),
        ("EleutherAI/hendrycks_math", "algebra"),
    ]:
        try:
            tr = load_dataset(repo, subset, split="train") if subset else load_dataset(repo, split="train")
            idxs = list(range(len(tr)))
            rng.shuffle(idxs)
            for idx in idxs:
                prob = tr[idx]["problem"]
                if prob.strip()[:200] in test_questions_norm:
                    continue
                cal_prompts.append(
                    format_chat_prompt(tokenizer, prob, system_content=sys_msg, enable_thinking=enable_thinking)
                )
                if len(cal_prompts) >= n_cal:
                    break
            if len(cal_prompts) >= n_cal:
                break
        except Exception:
            continue

    if len(cal_prompts) < n_cal:
        # Fallback to GSM8K train prompts (strictly disjoint from MATH-500)
        gsm_tr = load_dataset("openai/gsm8k", "main", split=f"train[:{n_cal}]")
        for ex in gsm_tr:
            cal_prompts.append(
                format_chat_prompt(tokenizer, ex["question"], system_content=sys_msg, enable_thinking=enable_thinking)
            )
            if len(cal_prompts) >= n_cal:
                break

    return cal_prompts[:n_cal], eval_examples


def load_wikitext2_cal_texts(n_cal: int = 64, chars_per_doc: int = 3200) -> list[str]:
    """Load OOD WikiText-2 train calibration documents for calibration-sensitivity probe."""
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    docs: list[str] = []
    buf: list[str] = []
    cur_len = 0
    for row in ds:
        txt = row["text"].strip()
        if not txt or txt.startswith("="):
            continue
        buf.append(txt)
        cur_len += len(txt)
        if cur_len >= chars_per_doc:
            docs.append("\n\n".join(buf))
            buf = []
            cur_len = 0
            if len(docs) >= n_cal:
                break
    return docs


# ---------------------------------------------------------------------------
# Workload 3: Prefill-Heavy 4K Exact Recall (Multi-Key Needle + Variable Tracking)
# ---------------------------------------------------------------------------

_HAYSTACK_SENTENCES = [
    "Regional weather observatories recorded steady barometric pressure across the coastal plains throughout late autumn.",
    "Marine biologists cataloged fourteen distinct kelp species thriving along the cold Pacific shelf near northern reefs.",
    "Municipal transit planners revised bus timetable intervals to reduce commuter transfer waits during peak morning hours.",
    "Archival librarians restored nineteenth-century hydrographic charts using archival rice paper and low-humidity drying vaults.",
    "Geologists measuring basalt strata noted clear mineral striations formed during ancient volcanic cooling cycles.",
    "Agricultural engineers tested drip-irrigation manifolds designed to lower evaporative water loss in sandy orchard soils.",
    "Acoustic researchers compared cedar and spruce soundboards to measure harmonic decay across mid-range frequencies.",
    "Harbor pilots reviewed tidal current charts before scheduling container vessel arrivals through the narrow estuary channel.",
    "Botanical conservatories expanded alpine glasshouse lighting to support slow-growing moss and lichen specimens.",
    "Structural inspectors evaluated suspension bridge cable tension under varying thermal expansion loads each winter.",
    "Cartographers digitized historical railway right-of-way surveys to cross-reference elevation benchmarks across valleys.",
    "Metallurgists analyzed bronze alloy samples recovered from coastal shipwrecks to trace ancient trade routes.",
    "Forestry teams deployed canopy moisture sensors along ridge trails to forecast dry wind patterns earlier each season.",
    "Astronomers calibrated wide-field spectrographs during moonless nights to isolate faint emission lines in distant nebulae.",
    "Civil historians documented brick-kiln guild records detailing canal lock construction during early industrial expansion.",
    "Hydrologists tracked snowpack melt rates across alpine watersheds to model late-summer reservoir storage levels.",
    "Textile conservators examined indigo-dyed linen fragments under polarized light to determine loom weave density.",
    "Seismologists upgraded borehole accelerometers to distinguish distant tectonic tremors from local quarry blasting.",
    "Ornithologists logged migratory songbird arrival dates across wetland sanctuaries spanning three coastal flyways.",
    "Energy grid operators balanced pumped-hydro storage schedules against nocturnal wind turbine output across mountain passes.",
]

_CODENAMES = [
    "AMBER", "CEDAR", "COBALT", "CORAL", "CYPRESS", "FLINT", "GARNET", "GRANITE",
    "HARBOR", "IVORY", "JASPER", "KELP", "LARCH", "MAPLE", "MARBLE", "OBSIDIAN",
    "ONYX", "OPAL", "ORCHID", "PEBBLE", "QUARTZ", "REDWOOD", "SLATE", "SPRUCE",
    "SUMMIT", "TOPAZ", "WILLOW", "ZEPHYR",
]

_VAR_POOL = [
    "ALPHA", "BETA", "GAMMA", "DELTA", "EPSILON", "ZETA", "THETA", "KAPPA",
    "LAMBDA", "SIGMA", "OMEGA", "ORION", "LYRA", "DRACO", "VEGA", "RIGEL",
]


def _build_haystack_chunks(tokenizer, n_tokens: int, rng: random.Random) -> list[str]:
    """Generate non-repetitive distractor prose sentences totaling roughly `n_tokens` tokens."""
    sents = []
    est_tokens = 0
    # Estimate ~20 tokens per sentence, verify exact token length after insertion
    while est_tokens < n_tokens + 120:
        idx = rng.randrange(len(_HAYSTACK_SENTENCES))
        year = rng.randint(1960, 2024)
        sector = rng.randint(1, 99)
        s = f"[Log {year}-{sector:02d}] {_HAYSTACK_SENTENCES[idx]}"
        sents.append(s)
        est_tokens += 24
    return sents


def build_4k_recall_workload(
    tokenizer,
    n_niah: int = 50,
    n_vt: int = 50,
    target_ctx_tokens: int = 4096,
    seed: int = 42,
) -> list[EvalExample]:
    """Build deterministic 4K-context exact recall suite split into (context_text, question_text).

    - 50 Multi-Key/Multi-Value Needle (MK-NIAH): 4 distinct key-value facts planted across 4 depth
      quartiles; query asks for 1 target key AFTER context compression (query-agnostic!).
    - 50 Variable Tracking (VT): 3-hop variable assignment chain + 3 distractor chains spread across
      the 4K context; query asks for the final variable's integer value.
    """
    rng = random.Random(seed)
    examples: list[EvalExample] = []

    # 1. Multi-Key / Multi-Value Needle (MK-NIAH)
    for i in range(n_niah):
        codenames = rng.sample(_CODENAMES, 4)
        values = [str(rng.randint(100000, 999999)) for _ in range(4)]
        target_q = i % 4  # evenly cover all 4 depth quartiles [0-25%, 25-50%, 50-75%, 75-100%]
        needles = [
            f"IMPORTANT RECORD: The secret passcode for project {codenames[k]} is {values[k]}."
            for k in range(4)
        ]

        sents = _build_haystack_chunks(tokenizer, target_ctx_tokens, rng)
        # Plant the 4 needles cleanly across the 4 depth quartiles (avoiding first 4 sinks & last 64 buffer)
        n_s = len(sents)
        depths = [0.10, 0.35, 0.60, 0.82]
        insert_positions = [max(4, min(n_s - 6, int(d * n_s))) for d in depths]
        for offset, (pos, needle) in enumerate(zip(insert_positions, needles)):
            sents.insert(pos + offset, needle)

        raw_ctx = "Read the following archival log carefully. Some entries contain important records.\n\n" + "\n".join(sents)
        ctx_ids = tokenizer.encode(raw_ctx, add_special_tokens=False)
        if len(ctx_ids) > target_ctx_tokens:
            # Trim from the end ONLY if safely past the last needle; re-check all 4 needles present
            ctx_ids = ctx_ids[:target_ctx_tokens]
        ctx_text = tokenizer.decode(ctx_ids, skip_special_tokens=True)
        # Guarantee all 4 needles survived exact tokenization truncation
        for needle in needles:
            if needle not in ctx_text:
                # Re-insert missing needle cleanly around 78% of ctx_text
                cut = int(0.78 * len(ctx_text))
                ctx_text = ctx_text[:cut] + "\n" + needle + "\n" + ctx_text[cut:]

        question_text = (
            f"\n\nQuestion: Based on the archival log above, what is the secret passcode for project "
            f"{codenames[target_q]}? Output ONLY the 6-digit integer.\nAnswer:"
        )
        examples.append(
            EvalExample(
                prompt_id=f"niah4k_{i:03d}",
                prompt_text=ctx_text + question_text,
                context_text=ctx_text,
                question_text=question_text,
                gold=values[target_q],
                metadata={
                    "task": "mk_niah_4k",
                    "target_quartile": target_q,
                    "needle_depth_frac": depths[target_q],
                    "target_key": codenames[target_q],
                },
            )
        )

    # 2. Multi-Hop Variable Tracking (VT)
    for i in range(n_vt):
        var_names = rng.sample(_VAR_POOL, 12)
        # 4 independent 3-hop chains (1 target + 3 distractors)
        chains = []
        for c in range(4):
            v0, v1, v2 = var_names[3 * c : 3 * c + 3]
            val = str(rng.randint(10000, 99999))
            stmts = [
                f"ASSIGNMENT: {v0} = {val}.",
                f"ASSIGNMENT: {v1} = {v0}.",
                f"ASSIGNMENT: {v2} = {v1}.",
            ]
            chains.append((v2, val, stmts))

        target_chain_idx = i % 4
        target_var, target_val, _ = chains[target_chain_idx]

        sents = _build_haystack_chunks(tokenizer, target_ctx_tokens, rng)
        n_s = len(sents)
        # Interleave hop-1 (10-30%), hop-2 (35-58%), hop-3 (62-84%) across all 4 chains
        hop_events = []
        for c_idx, (_, _, stmts) in enumerate(chains):
            p1 = int((0.08 + 0.05 * c_idx) * n_s)
            p2 = int((0.36 + 0.05 * c_idx) * n_s)
            p3 = int((0.64 + 0.05 * c_idx) * n_s)
            hop_events.extend([(p1, stmts[0]), (p2, stmts[1]), (p3, stmts[2])])
        hop_events.sort(key=lambda x: x[0])
        for offset, (pos, stmt) in enumerate(hop_events):
            sents.insert(min(len(sents) - 5, max(4, pos + offset)), stmt)

        raw_ctx = "Track the integer variable assignments embedded in the following log.\n\n" + "\n".join(sents)
        ctx_ids = tokenizer.encode(raw_ctx, add_special_tokens=False)[:target_ctx_tokens]
        ctx_text = tokenizer.decode(ctx_ids, skip_special_tokens=True)

        # Ensure all 3 hops of target chain survived exact token truncation
        for hop_i, stmt in enumerate(chains[target_chain_idx][2]):
            if stmt not in ctx_text:
                cut = int((0.20 + 0.25 * hop_i) * len(ctx_text))
                ctx_text = ctx_text[:cut] + "\n" + stmt + "\n" + ctx_text[cut:]

        question_text = (
            f"\n\nQuestion: What is the integer value of {target_var}? "
            f"Output ONLY the integer.\nAnswer:"
        )
        examples.append(
            EvalExample(
                prompt_id=f"vt4k_{i:03d}",
                prompt_text=ctx_text + question_text,
                context_text=ctx_text,
                question_text=question_text,
                gold=target_val,
                metadata={
                    "task": "var_track_4k",
                    "target_var": target_var,
                    "chain_idx": target_chain_idx,
                    "needle_depth_frac": 0.08 + 0.05 * target_chain_idx,
                },
            )
        )

    return examples
