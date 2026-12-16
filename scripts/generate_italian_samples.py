"""Generate fixed-prompt samples from one or more checkpoints for the qualitative evaluation (D-302).

Runs on CPU or any CUDA GPU (SDPA attention by default, no FlashAttention or KV cache needed), so
it works on a laptop: a 146M model needs a few minutes per checkpoint on CPU for the default
23 prompts x 2 decoding modes x 80 tokens.

Writes to ``--out-dir``:
  samples.jsonl      one record per checkpoint x prompt x mode, with simple automatic indicators
  side_by_side.md    every prompt with all checkpoints' continuations next to each other
  rubric_blind.csv   all continuations in a shuffled order without the checkpoint name, for scoring
  blind_key.json     sample_id -> checkpoint and mode (open only after scoring)
  summary.json       automatic indicators averaged per checkpoint and mode

Example:
  python scripts/generate_italian_samples.py \
      --checkpoint base=baselines/50b/final_l3_mix.pt \
      --checkpoint r0=runs/adapt_r0/final.pt --checkpoint r20=runs/adapt_r20/final.pt \
      --out-dir runs/samples/main
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_italian_benchmarks import linux_paths_loadable  # noqa: E402
from model import MiniPLE, MiniPLEConfig  # noqa: E402
from tokenizer_utils import load_fixed_nanochat_tokenizer  # noqa: E402

DEFAULT_PROMPTS = ROOT / "project/eval/italian_prompts.json"
# Function words that are frequent in one language and (almost) never words in the other.
# Ambiguous forms such as "a", "i", "in", "come", "no", "per", "do" are deliberately left out.
ITALIAN_WORDS = frozenset(
    "il lo la gli le un una uno di del della dello dei degli delle che non con sono è e ed nel "
    "nella nei nelle anche più ma questo questa questi queste al alla ai alle dal dalla da ha hanno "
    "molto tra fra quando perché se sul sulla cui loro essere stato stata erano già così "
    "ancora sempre poi però tutto tutti ogni suo sua suoi sue mio mia".split())
ENGLISH_WORDS = frozenset(
    "the and of to is are was were that this with for from by which have has it its be been not "
    "they their will would can an or at on you we he she his her there what when who also than "
    "these those into about after before most such".split())
WORD_RE = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?", re.UNICODE)


def language_shares(text: str) -> dict[str, Any]:
    """Heuristic language indicator from function-word counts (not a language identifier)."""
    words = [w.lower() for w in WORD_RE.findall(text)]
    words = [w.split("'")[-1] if "'" in w else w for w in words]  # l'università -> università
    it = sum(w in ITALIAN_WORDS for w in words)
    en = sum(w in ENGLISH_WORDS for w in words)
    total = it + en
    return {"words": len(words), "it_function_words": it, "en_function_words": en,
            "en_share": en / total if total else None}


def repeated_ngram_share(token_ids: list[int], n: int = 4) -> float | None:
    """Share of n-grams that already occurred earlier in the same continuation (loops, copying)."""
    grams = [tuple(token_ids[i:i + n]) for i in range(len(token_ids) - n + 1)]
    if not grams:
        return None
    seen, repeats = set(), 0
    for gram in grams:
        repeats += gram in seen
        seen.add(gram)
    return repeats / len(grams)


def sample_next(logits: torch.Tensor, mode: str, temperature: float, top_k: int, top_p: float,
                generator: torch.Generator | None) -> int:
    logits = logits.float().cpu()
    if mode == "greedy":
        return int(logits.argmax())
    logits = logits / temperature
    if top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    if top_p < 1.0:
        sorted_probs, order = torch.sort(probs, descending=True)
        keep = sorted_probs.cumsum(0) - sorted_probs < top_p  # always keeps the top token
        filtered = torch.zeros_like(probs)
        filtered[order[keep]] = sorted_probs[keep]
        probs = filtered / filtered.sum()
    return int(torch.multinomial(probs, 1, generator=generator))


@torch.inference_mode()
def generate(model: MiniPLE, prompt_ids: list[int], max_new_tokens: int, mode: str, *, bos: int,
             device: torch.device, autocast_dtype: torch.dtype | None, temperature: float = 1.0,
             top_k: int = 20, top_p: float = 0.95, seed: int = 0) -> tuple[list[int], bool]:
    """Plain autoregressive decoding without a KV cache. Stops early at a BOS (document end)."""
    generator = torch.Generator().manual_seed(seed) if mode == "sampled" else None
    ids = list(prompt_ids)
    new: list[int] = []
    limit = model.cfg.max_seq_len
    for _ in range(max_new_tokens):
        window = torch.tensor([ids[-limit:]], dtype=torch.long, device=device)
        with torch.autocast(device.type, dtype=autocast_dtype or torch.float32,
                            enabled=autocast_dtype is not None):
            hidden = model._decoder(window)[0, -1]
            logits = F.linear(hidden, model.token_embedding.weight)
        token = sample_next(logits, mode, temperature, top_k, top_p, generator)
        if token == bos:
            return new, True
        ids.append(token)
        new.append(token)
    return new, False


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def load_model(path: Path, attn: str, device: torch.device) -> MiniPLE:
    with linux_paths_loadable():
        state = torch.load(path, map_location="cpu", weights_only=False)  # trusted course/own files only
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    cfg.attn_backend = attn
    cfg.gradient_checkpointing = False
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()


def parse_checkpoint(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError("use NAME=PATH, e.g. base=baselines/50b/final_l3_mix.pt")
    name, path = spec.split("=", 1)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise argparse.ArgumentTypeError(f"invalid checkpoint name {name!r}")
    return name, Path(path)


def write_side_by_side(path: Path, prompts: list[dict], records: list[dict], names: list[str],
                       modes: list[str]) -> None:
    by_key = {(r["prompt_id"], r["checkpoint"], r["mode"]): r for r in records}
    lines = ["# Side-by-side samples", "",
             "Generated by `scripts/generate_italian_samples.py`. The prompt is in **bold**; the "
             "continuation follows it. `en_share` is the heuristic share of English function words "
             "(0 = Italian only), `rep4` the share of repeated 4-grams.", ""]
    for prompt in prompts:
        lines += [f"## {prompt['id']} ({prompt['lang']}, {prompt['category']})", "",
                  f"Look for: {prompt['look_for']}", ""]
        for mode in modes:
            for name in names:
                r = by_key[(prompt["id"], name, mode)]
                share = r["language"]["en_share"]
                share_text = "n/a" if share is None else f"{share:.2f}"
                rep = "n/a" if r["rep4"] is None else f"{r['rep4']:.2f}"
                shown_prompt = r["prompt"].replace("\n", " ⏎ ")
                shown_text = r["continuation"].replace("\n", " ⏎ ")
                lines += [f"**{name} / {mode}** (en_share {share_text}, rep4 {rep}"
                          f"{', stopped at document end' if r['stopped_at_bos'] else ''}):", "",
                          f"> **{shown_prompt}**{shown_text}", ""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_blind_rubric(directory: Path, records: list[dict], seed: int) -> None:
    order = list(range(len(records)))
    random.Random(seed).shuffle(order)
    key = {}
    # UTF-8 with a BOM: without it Excel misreads the accented letters.
    with (directory / "rubric_blind.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "prompt_id", "lang", "prompt", "continuation",
                         "language_0_2", "grammar_0_2", "coherence_0_2", "facts_ok_wrong_na",
                         "notes"])
        for position, index in enumerate(order, start=1):
            r = records[index]
            sample_id = f"S{position:03d}"
            key[sample_id] = {"checkpoint": r["checkpoint"], "mode": r["mode"],
                              "prompt_id": r["prompt_id"]}
            writer.writerow([sample_id, r["prompt_id"], r["lang"], r["prompt"], r["continuation"],
                             "", "", "", "", ""])
    (directory / "blind_key.json").write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")


def summarize(records: list[dict]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for r in records:
        group = summary.setdefault(r["checkpoint"], {}).setdefault(r["mode"], {
            "it_prompts": {"en_share": [], "rep4": []}, "en_prompts": {"en_share": [], "rep4": []}})
        bucket = group["it_prompts" if r["lang"] == "it" else "en_prompts"]
        if r["language"]["en_share"] is not None:
            bucket["en_share"].append(r["language"]["en_share"])
        if r["rep4"] is not None:
            bucket["rep4"].append(r["rep4"])
    for modes in summary.values():
        for group in modes.values():
            for bucket in group.values():
                for metric, values in list(bucket.items()):
                    bucket[metric] = {"mean": sum(values) / len(values) if values else None,
                                      "n": len(values)}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", action="append", type=parse_checkpoint, required=True,
                        metavar="NAME=PATH", help="Repeat for every model to compare")
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "baselines/validation",
                        help="Directory with the frozen tokenizer")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--modes", nargs="+", choices=["greedy", "sampled"], default=["greedy", "sampled"])
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=1337,
                        help="Sampling seed base: the prompt at position k of the prompts file "
                             "(from 0) uses seed + k for every checkpoint")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--attn", choices=["sdpa", "flash"], default="sdpa")
    parser.add_argument("--only", nargs="+", help="Only these prompt ids (quick checks)")
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.temperature <= 0 or not 0 < args.top_p <= 1:
        parser.error("--max-new-tokens and --temperature must be positive, --top-p in (0, 1]")
    names = [name for name, _ in args.checkpoint]
    if len(set(names)) != len(names):
        parser.error("checkpoint names must be unique")
    if args.out_dir.exists() and (not args.out_dir.is_dir() or any(args.out_dir.iterdir())):
        parser.error(f"--out-dir {args.out_dir} already has content; use a fresh directory "
                     "(it may hold a scored rubric_blind.csv)")

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto"
                          else args.device)
    autocast_dtype = None
    if device.type == "cuda":
        autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))["prompts"]
    # Position in the whole file, so --only gives each prompt the same seed as a full run.
    seeds = {p["id"]: args.seed + position for position, p in enumerate(prompts)}
    if args.only:
        prompts = [p for p in prompts if p["id"] in set(args.only)]
        if not prompts:
            parser.error("--only matched no prompt id")
    tokenizer, _ = load_fixed_nanochat_tokenizer(args.data_dir)
    bos = tokenizer.token_to_id("<|bos|>")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    records, checkpoints = [], {}
    for name, path in args.checkpoint:
        checkpoints[name] = {"path": str(path), "sha256": sha256_file(path)}
        model = load_model(path, args.attn, device)
        start = time.perf_counter()
        for prompt in prompts:
            prompt_ids = [bos] + tokenizer.encode(prompt["text"], add_special_tokens=False).ids
            for mode in args.modes:
                seed = seeds[prompt["id"]]
                new, stopped = generate(model, prompt_ids, args.max_new_tokens, mode, bos=bos,
                                        device=device, autocast_dtype=autocast_dtype,
                                        temperature=args.temperature, top_k=args.top_k,
                                        top_p=args.top_p, seed=seed)
                text = tokenizer.decode(new, skip_special_tokens=False)
                records.append({
                    "checkpoint": name, "prompt_id": prompt["id"], "lang": prompt["lang"],
                    "category": prompt["category"], "mode": mode,
                    "seed": seed if mode == "sampled" else None,
                    "prompt": prompt["text"], "continuation": text, "new_tokens": len(new),
                    "stopped_at_bos": stopped, "language": language_shares(text),
                    "rep4": repeated_ngram_share(new),
                })
        checkpoints[name]["seconds"] = time.perf_counter() - start
        print(f"{name}: {len(prompts) * len(args.modes)} samples in {checkpoints[name]['seconds']:.0f} s",
              flush=True)
        del model

    with (args.out_dir / "samples.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    write_side_by_side(args.out_dir / "side_by_side.md", prompts, records, names, args.modes)
    write_blind_rubric(args.out_dir, records, args.seed)
    summary = {
        "checkpoints": checkpoints,
        "settings": {"max_new_tokens": args.max_new_tokens, "modes": args.modes,
                     "temperature": args.temperature, "top_k": args.top_k, "top_p": args.top_p,
                     "seed": args.seed, "device": str(device), "attn": args.attn,
                     "autocast": str(autocast_dtype), "torch": torch.__version__,
                     "prompts_file": str(args.prompts), "prompt_ids": [p["id"] for p in prompts]},
        "indicators": summarize(records),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
