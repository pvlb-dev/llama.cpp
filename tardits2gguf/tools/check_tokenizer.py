#!/usr/bin/env python3
"""End-to-end SmolLM2 tokenizer parity check for the TARDITS GGUF path.

Builds a tiny random-init level-1 HyperFormer checkpoint (vocab 49152), converts it
with `--tokenizer-dir build/tokenizers/smollm2`, then compares llama.cpp's exact ids
and detokenization against the HuggingFace `tokenizers` reference for a corpus that
covers whitespace, newlines, punctuation, digits, unicode, code and edge cases.

Usage (from the repo root):
    cd tardits2gguf && export UV_CACHE_DIR=../.uv-cache UV_PYTHON_INSTALL_DIR=../.uv/python
    uv run python tools/check_tokenizer.py

The SmolLM2 files are expected in build/tokenizers/smollm2/:
    tokenizer.json tokenizer_config.json
"""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARDITS_DIR = ROOT / "tardits2gguf"
DEFAULT_TOKENIZER_DIR = ROOT / "build" / "tokenizers" / "smollm2"
DEFAULT_WORK_DIR = ROOT / "build" / "tokenizer-check"

# (category, text) - non-special text must encode/decode exactly like HF.
CASES: list[tuple[str, str]] = [
    # plain English
    ("plain", "The quick brown fox jumps over the lazy dog."),
    ("plain", "Hello, world! How are you today?"),
    ("plain", "This is a test of the emergency broadcast system."),
    ("plain", "She sells sea shells by the sea shore."),
    ("plain", "A journey of a thousand miles begins with a single step."),
    ("plain", "The cat sat on the mat."),
    ("plain", "I have three apples and forty-two oranges."),
    ("plain", "Machine learning models learn from data."),
    ("plain", "FineWeb is a large-scale web dataset."),
    ("plain", "TARDITS is a hypercomplex language model."),
    ("plain", "GGUF is a binary file format for llama.cpp."),
    ("plain", "Tokenization should be reversible."),
    # leading / trailing / repeated whitespace
    ("whitespace", " leading space"),
    ("whitespace", "trailing space "),
    ("whitespace", " "),
    ("whitespace", "  "),
    ("whitespace", "   "),
    ("whitespace", "a  b"),
    ("whitespace", "one    two"),
    ("whitespace", "  indented line"),
    ("whitespace", " x "),
    ("whitespace", "a b c d"),
    # newlines and tabs
    ("newlines", "a\nb"),
    ("newlines", "\n"),
    ("newlines", "\n\n"),
    ("newlines", "line1\nline2\nline3"),
    ("newlines", "a\n\nb"),
    ("newlines", "a\r\nb"),
    ("newlines", "a\tb"),
    ("newlines", "\t\t"),
    ("newlines", "\tindented"),
    ("newlines", "a \t b"),
    # punctuation
    ("punctuation", "..."),
    ("punctuation", "?!"),
    ("punctuation", "Hello , world"),
    ("punctuation", "(parentheses)"),
    ("punctuation", "[brackets]"),
    ("punctuation", "{braces}"),
    ("punctuation", "a-b_c"),
    ("punctuation", "e.g., i.e."),
    ("punctuation", "\u201csmart quotes\u201d and \u2018single\u2019"),
    ("punctuation", "\u2014dash\u2014"),
    # digits
    ("digits", "0"),
    ("digits", "1234567890"),
    ("digits", "3.14159"),
    ("digits", "1,000,000"),
    ("digits", "2026-11-12"),
    ("digits", "0xDEADBEEF"),
    ("digits", "1e-9"),
    ("digits", "  42  "),
    ("digits", "3.14159265358979323846"),
    # unicode: accents, emoji, non-Latin, combining marks
    ("unicode", "caf\u00e9"),
    ("unicode", "na\u00efve"),
    ("unicode", "\u00fcber"),
    ("unicode", "\u00e9moji \U0001f600\U0001f680"),
    ("unicode", "\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8"),
    ("unicode", "\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440"),
    ("unicode", "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645"),
    ("unicode", "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e"),
    ("unicode", "\u0395\u03bb\u03bb\u03b7\u03bd\u03b9\u03ba\u03ac"),
    ("unicode", "\u00e5\u00e4\u00f6"),
    ("unicode", "e\u0301"),                                  # NFD combining acute
    ("unicode", "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466"),  # ZWJ family
    ("unicode", "\u4e2d\u6587\uff0c\u6807\u70b9\u3002"),
    ("unicode", "\u00a1Hola! \u00bfQu\u00e9?"),
    # long words
    ("long_words", "antidisestablishmentarianism"),
    ("long_words", "pneumonoultramicroscopicsilicovolcanoconiosis"),
    ("long_words", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
    ("long_words", "supercalifragilisticexpialidocious!"),
    ("long_words", "methylenedioxymethamphetamine"),
    # contractions
    ("contractions", "don't"),
    ("contractions", "I'm"),
    ("contractions", "we'll"),
    ("contractions", "they've"),
    ("contractions", "it's"),
    ("contractions", "can't"),
    ("contractions", "DON'T"),
    ("contractions", "rock'n'roll"),
    ("contractions", "'quoted'"),
    # code-ish
    ("code", "def f(x):\n    return x + 1\n"),
    ("code", "if (a && b) { return c; }"),
    ("code", 'print("hello")'),
    ("code", "x = [1, 2, 3]"),
    ("code", "SELECT * FROM t WHERE id = 42;"),
    ("code", "https://example.com/a?b=c&d=e"),
    ("code", '<div class="x">text</div>'),
    ("code", "foo_bar_baz"),
    ("code", "snake_case and camelCase"),
    # edge cases
    ("edge", ""),
    ("edge", "\u00a0"),            # non-breaking space
    ("edge", "\u200b"),            # zero-width space
    ("edge", "\u2581"),            # lower one eighth block (SPM marker)
    ("edge", "\u2028"),            # line separator
    ("edge", "a" * 64),
    ("edge", "\U0001d573\U0001d58a\U0001d591\U0001d591\U0001d594"),  # mathematical bold
]

# Added/special tokens: HF matches them even with add_special_tokens=False; llama.cpp
# needs parse_special=true. Both modes are probed and reported separately.
SPECIAL_CASES = ["<|endoftext|>", "<|im_start|>", "<repo_name>"]


def info(msg: str) -> None:
    print(msg, flush=True)


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def load_reference(tokenizer_json: Path):
    try:
        from tokenizers import Tokenizer
    except ImportError:
        fail("python package 'tokenizers' is missing (run: uv add tokenizers)")
    return Tokenizer.from_file(str(tokenizer_json))


def make_checkpoint(tokenizer_json: Path, ckpt: Path, seed: int) -> int:
    import torch
    from tardits.models.base import ModelConfig
    from tardits.models.hyper import HyperFormer

    data = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    model = data.get("model") or {}
    ids = list(model.get("vocab", {}).values())
    ids += [int(t["id"]) for t in data.get("added_tokens") or []]
    vocab_size = max(int(i) for i in ids) + 1

    torch.manual_seed(seed)
    cfg = ModelConfig(level=1, block_size=8, vocab_size=vocab_size, n_head=4,
                      n_embd=16, n_layer=2, dropout=0.0, norm="branch",
                      bidirectional=False)
    model = HyperFormer(cfg)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "config": cfg}, ckpt)
    info(f"checkpoint: {ckpt} (level=1 C=16 L=2 H=4 vocab={vocab_size} seed={seed})")
    return vocab_size


def convert(ckpt: Path, tokenizer_dir: Path, gguf: Path) -> None:
    cmd = [sys.executable, "-m", "tardits2gguf.convert",
           "--ckpt", str(ckpt), "--tokenizer-dir", str(tokenizer_dir),
           "-o", str(gguf), "--arch", "hyper"]
    info("convert: " + " ".join(cmd))
    subprocess.run(cmd, cwd=TARDITS_DIR, check=True)


def build_harness(cxx: str, binary: Path) -> None:
    cmd = [cxx, "-O2", "-std=c++17",
           f"-I{ROOT / 'include'}", f"-I{ROOT / 'ggml' / 'include'}",
           str(ROOT / "tardits2gguf" / "tools" / "tardits_tokenizer.cpp"),
           "-o", str(binary),
           f"-L{ROOT / 'build' / 'bin'}", "-lllama", "-lggml", "-lggml-base",
           f"-Wl,-rpath,{ROOT / 'build' / 'bin'}"]
    info("compile: " + " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def write_cases(path: Path, cases: list[tuple[str, str, int]]) -> None:
    with path.open("wb") as f:
        f.write(struct.pack("<I", len(cases)))
        for _category, text, flags in cases:
            data = text.encode("utf-8")
            f.write(struct.pack("<I", len(data)))
            f.write(data)
            f.write(struct.pack("<B", flags))


def read_results(path: Path) -> list[tuple[list[int], bytes]]:
    out: list[tuple[list[int], bytes]] = []
    with path.open("rb") as f:
        (n,) = struct.unpack("<I", f.read(4))
        for _ in range(n):
            (n_ids,) = struct.unpack("<i", f.read(4))
            ids = list(struct.unpack(f"<{n_ids}i", f.read(4 * n_ids))) if n_ids else []
            (n_text,) = struct.unpack("<i", f.read(4))
            text = f.read(n_text)
            if len(text) != n_text:
                fail("truncated harness output")
            out.append((ids, text))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check llama.cpp SmolLM2 tokenizer parity")
    ap.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR,
                    help="directory with tokenizer.json (+ tokenizer_config.json)")
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--cxx", default="g++")
    ap.add_argument("--no-rebuild", action="store_true",
                    help="reuse the existing checkpoint/GGUF if present (harness is always recompiled)")
    args = ap.parse_args(argv)

    tokenizer_dir = args.tokenizer_dir.resolve()
    tokenizer_json = tokenizer_dir / "tokenizer.json"
    if not tokenizer_json.is_file():
        fail(f"{tokenizer_json}: missing (download from "
             "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/tokenizer.json)")
    tokenizer_config = tokenizer_dir / "tokenizer_config.json"
    if not tokenizer_config.is_file():
        info(f"note: {tokenizer_config} missing, using defaults")
        tokenizer_config = None

    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    ckpt = work / "tiny_tardits.pt"
    gguf = work / "tiny_tardits.gguf"
    harness = work / "tardits_tokenizer"

    ref_tok = load_reference(tokenizer_json)
    info(f"reference: tokenizers {__import__('tokenizers').__version__} "
         f"vocab={ref_tok.get_vocab_size()}")

    if args.no_rebuild and ckpt.is_file():
        info(f"checkpoint: reusing {ckpt}")
    else:
        make_checkpoint(tokenizer_json, ckpt, args.seed)

    if args.no_rebuild and gguf.is_file():
        info(f"gguf: reusing {gguf}")
    else:
        convert(ckpt, tokenizer_dir, gguf)

    # always recompile: the harness is tiny, and a stale binary hides source fixes
    build_harness(args.cxx, harness)

    # main corpus (parse_special=false) + special probes in both modes
    run_cases: list[tuple[str, str, int]] = [("main", text, 0) for _cat, text in CASES]
    categories = [cat for cat, _text in CASES]
    for text in SPECIAL_CASES:
        run_cases.append(("special-unparsed", text, 0))   # deliberate difference
        run_cases.append(("special-parsed", text, 1))     # must match HF

    cases_bin = work / "cases.bin"
    out_bin = work / "out.bin"
    write_cases(cases_bin, run_cases)
    info(f"harness: {len(run_cases)} cases ({len(CASES)} corpus + "
         f"{2 * len(SPECIAL_CASES)} special probes)")
    proc = subprocess.run([str(harness), str(gguf), str(cases_bin), str(out_bin)],
                          cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout, proc.stderr, sep="", end="")
        fail("tokenizer harness failed")
    results = read_results(out_bin)

    mismatches: list[str] = []
    enc_pass = dec_pass = 0
    special_parsed_pass = special_unparsed_diff = 0
    per_category_pass: dict[str, int] = {}
    per_category_total: dict[str, int] = {}

    for i, ((category, text, _flags), (ids, decoded)) in enumerate(zip(run_cases, results)):
        ref_ids = list(ref_tok.encode(text, add_special_tokens=False).ids)
        ref_text = ref_tok.decode(ref_ids, skip_special_tokens=False).encode("utf-8")
        ids_ok = ids == ref_ids
        dec_ok = decoded == ref_text

        if category == "main":
            cat = categories[i]
            per_category_total[cat] = per_category_total.get(cat, 0) + 1
            if ids_ok:
                enc_pass += 1
            if dec_ok:
                dec_pass += 1
            if ids_ok and dec_ok:
                per_category_pass[cat] = per_category_pass.get(cat, 0) + 1
            if not ids_ok:
                mismatches.append(f"[{cat}] encode {text!r}: expected {ref_ids} got {ids}")
            if not dec_ok:
                mismatches.append(
                    f"[{cat}] detok {text!r}: expected {ref_text!r} got {decoded!r} (ids={ids})")
        elif category == "special-parsed":
            if ids_ok and dec_ok:
                special_parsed_pass += 1
            else:
                mismatches.append(
                    f"[special] parse_special=true {text!r}: expected {ref_ids} got {ids}; "
                    f"text expected {ref_text!r} got {decoded!r}")
        else:  # special-unparsed: HF matches added tokens, llama.cpp only with parse_special
            if not ids_ok:
                special_unparsed_diff += 1

    n = len(CASES)
    info("")
    info(f"corpus: {n} cases, {len(per_category_total)} categories")
    for cat in per_category_total:
        info(f"  {cat:13} {per_category_pass.get(cat, 0)}/{per_category_total[cat]}")
    info(f"encode: {enc_pass}/{n} PASS")
    info(f"detok : {dec_pass}/{n} PASS")
    info(f"special probes (parse_special=true): {special_parsed_pass}/{len(SPECIAL_CASES)} PASS")
    info(f"special probes (parse_special=false): {special_unparsed_diff}/{len(SPECIAL_CASES)} "
         f"differ as expected (HF matches added tokens without add_special_tokens)")
    if mismatches:
        info("")
        info(f"MISMATCHES ({len(mismatches)}):")
        for m in mismatches[:100]:
            info("  " + m)
        info("")
        info(f"RESULT: FAIL ({enc_pass}/{n} encode, {dec_pass}/{n} detok, "
             f"{special_parsed_pass}/{len(SPECIAL_CASES)} special)")
        return 1
    info("")
    info(f"RESULT: PASS ({enc_pass}/{n} encode, {dec_pass}/{n} detok, "
         f"{special_parsed_pass}/{len(SPECIAL_CASES)} special)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
