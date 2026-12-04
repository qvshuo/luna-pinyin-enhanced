# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy", "tokenizers"]
# ///
"""从朙月拼音词库和 Qwen 概率构建 enhanced.gram。"""

import argparse
import bz2
from collections import defaultdict
import hashlib
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

import numpy as np
from tokenizers import Tokenizer

from distill import DICT_OUTPUT, PROMPTS, PUBLISHED_DICTS, RESULT, TABLES, checked_logits, rows, score_words, tokens

FLOOR = 500
LIMIT = 70_661_164
HAN = re.compile(r"[\u3400-\u9fff]{1,4}")
SENTENCE = re.compile(r"[\u3400-\u9fff]{9,24}")
PROMPT = PROMPTS[1]
MIN_CONDITIONAL = -8.5
MIN_PMI = 2.


def vocabulary(directory):
    words = {}
    for name in TABLES:
        for _, fields in rows((directory / name).read_text(encoding="utf-8-sig")):
            if fields and len(fields) == 3 and fields[1] and fields[2].isdecimal() and HAN.fullmatch(fields[0]):
                word, _, weight = fields
                if int(weight) >= FLOOR:
                    words[word] = max(int(weight), words.get(word, 0))
    if not words:
        raise ValueError(f"No 1–4 character words with weight ≥ {FLOOR}")
    return words


def natural_marginal(engine, tokenizer, path):
    prefixes = set()
    with bz2.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            fields = line.rstrip("\r\n").split("\t", 2)
            if len(fields) != 3 or fields[1] != "cmn":
                continue
            sentence = fields[2].strip("。！？?!")
            if SENTENCE.fullmatch(sentence):
                key = hashlib.sha256(sentence.encode()).digest()
                if key[0] >= 32:
                    prefixes.add(sentence[:min(len(sentence) - 1, 4 + key[1] % 12)])
    selected = sorted(prefixes, key=lambda text: hashlib.sha256(text.encode()).digest())[:1800]
    if not selected:
        raise ValueError(f"No matching Mandarin Chinese sentences in {path}")
    ids = [tokens(tokenizer, PROMPT + prefix) for prefix in selected]
    total = np.zeros(engine.vocab)
    for row in engine.score([(path, [(len(path) - 1, [])]) for path in ids]):
        total += np.exp(row)
    return total / len(ids)


def token_trie(tokenizer, priors):
    nodes = [{}]
    terminals = [[]]
    for word in sorted(priors):
        node = 0
        for token in tokens(tokenizer, word):
            if token not in nodes[node]:
                nodes[node][token] = len(nodes)
                nodes.append({})
                terminals.append([])
            node = nodes[node][token]
        if node:
            terminals[node].append(word)
    return nodes, terminals


def aligned_matches(engine, tokenizer, priors):
    nodes, terminals = token_trie(tokenizer, priors)
    roots = sorted(nodes[0])
    singles = np.array([i for i, t in enumerate(roots) if terminals[nodes[0][t]]], dtype=int)
    baselines = np.array([min(priors[w] for w in terminals[nodes[0][roots[i]]]) for i in singles])
    branches = np.array([i for i, t in enumerate(roots) if nodes[nodes[0][t]]], dtype=int)
    aligned = {}

    def scan(words):
        missing = [word for word in words if word not in aligned]
        for start in range(0, len(missing), engine.batch):
            contexts = {word: tokens(tokenizer, PROMPT + word) for word in missing[start:start + engine.batch]}
            matches = defaultdict(list)

            def emit(context, suffix, node, probability):
                for word in terminals[node]:
                    pmi = probability - priors[word]
                    if pmi >= MIN_PMI and tokens(tokenizer, PROMPT + context + word) == contexts[context] + suffix:
                        matches[context].append((word, probability, pmi))

            pending = []
            requests = [(ids, [(len(ids)-1, roots)]) for ids in contexts.values()]
            for context, probabilities in zip(contexts, engine.score(requests), strict=True):
                values = np.asarray(probabilities)
                pmi = values[singles] - baselines
                eligible = np.flatnonzero((values[singles] >= MIN_CONDITIONAL) & (pmi >= MIN_PMI))
                for j in sorted(eligible, key=lambda j: (-values[singles[j]] - .65*pmi[j], singles[j]))[:120]:
                    i = singles[j]
                    token = roots[i]
                    emit(context, (token,), nodes[0][token], probabilities[i])
                next_nodes = branches[values[branches] >= MIN_CONDITIONAL]
                for i in sorted(next_nodes, key=lambda i: (-values[i], i))[:6]:
                    token = roots[i]
                    pending.append((context, probabilities[i], (token,), nodes[0][token]))

            while pending:
                requests = []
                for context, _, suffix, node in pending:
                    ids = contexts[context] + suffix
                    requests.append((ids, [(len(ids)-1, sorted(nodes[node]))]))
                queued = defaultdict(list)
                for (context, probability, suffix, node), values in zip(pending, engine.score(requests), strict=True):
                    for (token, child), logp in zip(sorted(nodes[node].items()), values, strict=True):
                        score = probability + logp
                        if score < MIN_CONDITIONAL:
                            continue
                        continuation = suffix + (token,)
                        if terminals[child]:
                            emit(context, continuation, child, score)
                        if nodes[child]:
                            queued[context].append((score, continuation, child))
                pending = [(context, *item) for context, branch in queued.items()
                           for item in sorted(branch, key=lambda x: (-x[0], x[1]))[:6]]

            for context in contexts:
                aligned[context] = sorted(matches[context], key=lambda x: (-x[1] - .65*x[2], x[0]))[:120]

    frequent = sorted(priors, key=lambda word: (-priors[word], word))[:5000]
    scan(frequent)
    combinations = {}
    for first in frequent:
        for second, condition, _ in aligned[first][:16]:
            combined = first + second
            if len(combined) <= 4 and second in aligned and condition >= -5.3:
                combinations[combined] = max(priors[first] + condition, combinations.get(combined, -math.inf))
    selected = sorted(combinations, key=lambda word: (-combinations[word], word))[:2500]
    scan(selected)
    return aligned, selected


def continuations(engine, tokenizer, contexts):
    ordered = sorted(contexts)
    ends = sorted({ids[0] for mark in "。？！；\n" if len(ids := tokens(tokenizer, mark)) == 1})
    for start in range(0, len(ordered), 256):
        chunk = ordered[start:start + 256]
        ids = [tokens(tokenizer, PROMPT + word) for word in chunk]
        requests = [(path, [(len(path)-1, [])]) for path in ids]
        for word, row in zip(chunk, engine.score(requests), strict=True):
            logp = np.asarray(row, dtype="<f4")
            ids = np.flatnonzero(logp >= -11)
            stop = float(np.logaddexp.reduce(logp[ends], initial=-math.inf))
            yield word, ids, logp[ids], stop
        print(f"grammar contexts {start + len(chunk)}/{len(ordered)}", flush=True)


def write_scores(tsv, tokenizer, continuations, words, aligned, word_logp, marginal):
    surfaces = sorted(words)
    indices = {word: index for index, word in enumerate(surfaces)}
    natural = np.zeros(len(words))
    alphabet = np.full((len(marginal), 4), -1, dtype="i4")
    for tid, text in enumerate(tokenizer.decode_batch([[i] for i in range(len(marginal))], skip_special_tokens=True)):
        for end in range(1, min(4, len(text)) + 1):
            index = indices.get(text[:end])
            if index is not None:
                alphabet[tid, end - 1] = index
                natural[index] += marginal[tid]
    prior = np.log(np.maximum(1e-14, .65 * natural +
                            .35 * np.array([math.exp(word_logp[word]) for word in surfaces])))
    with tsv.open("w", encoding="utf-8") as output:
        for context, token_ids, logp, stop in continuations:
            ids = alphabet[token_ids].reshape(-1)
            valid = ids >= 0
            unique, inverse = np.unique(ids[valid], return_inverse=True)
            sums = np.bincount(inverse, weights=np.repeat(np.exp(logp), 4)[valid])
            probable = {int(i): math.log(float(p)) for i, p in zip(unique, sums, strict=True) if p >= .0013}
            for word, logp, _ in aligned.get(context, ()):
                if word in indices and logp >= math.log(.0013):
                    index = indices[word]
                    probable[index] = max(logp, probable.get(index, -math.inf))
            for index, logp in probable.items():
                tail = surfaces[index]
                gain = logp - prior[index]
                if len(context) + len(tail) >= 3 and gain >= 1.6:
                    score = min(5., max(0., .53 * gain + .23 * (logp + 5.)))
                    output.write(f"{context}{tail}\t{round((10. + score) * 10000)}\n")
            if len(context) > 1 and stop >= -2.25:
                score = 14. + min(2.2, .6 + 1.25 * (stop + 2.25))
                output.write(f"{context}$\t{round(score * 10000)}\n")


def build(work):
    output = RESULT / "enhanced.gram"
    if output.exists():
        raise FileExistsError(output)
    words = vocabulary(DICT_OUTPUT if DICT_OUTPUT.exists() else PUBLISHED_DICTS)
    tokenizer = Tokenizer.from_file(os.environ["RIME_TOKENIZER"])
    tsv = work / "grammar.tsv"
    with checked_logits(tokenizer, work / "logits.log") as engine:
        word_logp = {word: second for word, _, second in score_words(engine, tokenizer, words)}
        marginal = natural_marginal(engine, tokenizer, Path(os.environ["RIME_SENTENCES"]))
        aligned, selected = aligned_matches(engine, tokenizer, word_logp)
        contexts = words.copy()
        for word in selected:
            weight = max((min(words.get(word[:i], 0), words.get(word[i:], 0))
                          for i in range(1, len(word))), default=0)
            if weight and HAN.fullmatch(word):
                contexts[word] = max(weight, contexts.get(word, 0))
        write_scores(tsv, tokenizer, continuations(engine, tokenizer, contexts),
                     words, aligned, word_logp, marginal)

    if not tsv.stat().st_size:
        raise ValueError("No collocations pass the grammar thresholds")
    RESULT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RESULT) as directory:
        candidate = Path(directory) / "enhanced.gram"
        subprocess.run([Path("gram_tool").resolve(), "build", tsv, candidate], check=True)
        size = candidate.stat().st_size
        with candidate.open("rb") as file:
            header, _, units, _ = struct.unpack("<32sIIi", file.read(44))
        if not header.startswith(b"Rime::Grammar/1.0") or size != 44 + 4 * units or size > LIMIT:
            raise ValueError(f"Invalid grammar or size above {LIMIT} bytes")
        candidate.rename(output)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    with tempfile.TemporaryDirectory(prefix="rime-distill.") as directory:
        build(Path(directory))
