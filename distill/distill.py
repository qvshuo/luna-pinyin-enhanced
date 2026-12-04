# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy", "tokenizers", "scikit-learn==1.7.2"]
# ///
"""蒸馏朙月拼音中文扩展词频。"""

import argparse
from collections import defaultdict
from contextlib import closing, contextmanager
import itertools
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

FROST = ("8105", "41448", "base")
EXTENSIONS = ("zhwiki", "zhwiktionary", "buzzwords", "yuanshen")
TABLES = tuple(f"{name}.dict.yaml" for name in (*FROST, *EXTENSIONS))
PUBLISHED_DICTS = Path(__file__).resolve().parents[1] / "cn_dicts"
RESULT = Path("result")
DICT_OUTPUT = RESULT / "cn_dicts"


def rows(text):
    text = text.replace("\r\n", "\n")
    header, separator, body = text.partition("\n...\n")
    if not separator:
        raise ValueError("Missing Rime dictionary header")
    yield header + separator, None
    comments = True
    for line in body.splitlines(keepends=True):
        if line.strip() == "# no comment":
            comments = False
            yield line, None
        elif not line.strip() or (comments and line.startswith("#")):
            yield line, None
        else:
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) not in (2, 3) or not fields[0]:
                raise ValueError(f"Invalid Rime dictionary row {line!r}")
            yield line, fields


PROMPTS = ("中文常见词条：", "下面是一段日常中文：")


class Logits:
    def __init__(self, binary, model, batch, context, log_path):
        self.batch = batch
        self.log_path = log_path
        with log_path.open("wb") as error:
            self.process = subprocess.Popen(
                [str(binary.resolve()), str(model.resolve()), str(batch), str(context)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=error,
            )
        try:
            self.vocab = int(self.process.stdout.readline())
            if not re.search(rb"offloaded (\d+)/\1 layers to GPU", log_path.read_bytes()):
                raise RuntimeError("Backend did not offload every model layer to the GPU")
        except (ValueError, RuntimeError) as error:
            self.close()
            raise RuntimeError(f"GPU initialization failed, see {log_path}: {error}") from error

    def close(self):
        if self.process.stdin and not self.process.stdin.closed:
            self.process.stdin.close()
        if self.process.stdout and not self.process.stdout.closed:
            self.process.stdout.close()
        try:
            self.process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def tokenize(self, text):
        data = text.encode("utf-8")
        self.process.stdin.write(f"tokenize {len(data)}\n".encode() + data)
        self.process.stdin.flush()
        result = list(map(int, self.process.stdout.readline().split()))
        if not result or result[0] != len(result) - 1:
            raise RuntimeError(f"Tokenizer failed, see {self.log_path}")
        return result[1:]

    def score(self, paths):
        for offset in range(0, len(paths), self.batch):
            batch = paths[offset:offset + self.batch]
            request = [f"score {len(batch)}"]
            expected = []
            for tokens, positions in batch:
                request.append(f"{len(tokens)} {len(positions)}")
                request.append(" ".join(map(str, tokens)))
                for pos, targets in positions:
                    line = [pos, len(targets), *targets]
                    request.append(" ".join(map(str, line)))
                    expected.append(len(targets) or self.vocab)
            try:
                self.process.stdin.write(("\n".join(request) + "\n").encode())
                self.process.stdin.flush()
            except BrokenPipeError as error:
                raise RuntimeError(f"Model process exited, see {self.log_path}") from error
            for count in expected:
                data = self.process.stdout.read(4 * count)
                if len(data) != 4 * count:
                    raise RuntimeError(f"Incomplete logits row, see {self.log_path}")
                yield struct.unpack(f"<{count}f", data)


def tokens(tokenizer, text):
    return tuple(tokenizer.encode(text, add_special_tokens=False).ids)


@contextmanager
def checked_logits(tokenizer, log):
    with closing(Logits(Path(os.environ["RIME_LOGITS"]), Path(os.environ["RIME_MODEL"]), 16, 128, log)) as engine:
        for text in (*PROMPTS, PROMPTS[1] + "搜索"):
            if tuple(engine.tokenize(text)) != tokens(tokenizer, text):
                raise ValueError("模型与 tokenizer 不匹配")
        yield engine


def probability_edges(engine, paths, known):
    """每段前缀只请求一次概率。"""
    queries = defaultdict(set)
    for path, start in paths:
        for i in range(start, len(path)):
            parent, target = path[:i], path[i]
            if (parent, target) not in known:
                queries[parent].add(target)
    leaves = []
    remaining = set(queries)
    for parent in sorted(queries, key=lambda x: (-len(x), x)):
        if parent not in remaining:
            continue
        positions = []
        for i in range(1, len(parent) + 1):
            prefix = parent[:i]
            if prefix in remaining:
                remaining.remove(prefix)
                positions.append((i - 1, sorted(queries[prefix])))
        leaves.append((parent, positions))
    batch = sorted(leaves, key=lambda pair: (len(pair[0]), pair[0]))
    result = {}
    output = engine.score(batch)
    for parent, positions in batch:
        for index, ids in positions:
            history = parent[:index + 1]
            result.update(((history, token), float(p)) for token, p in zip(ids, next(output), strict=True))
    return result


def shared_prefix_size(left, right):
    return sum(1 for _ in itertools.takewhile(lambda pair: pair[0] == pair[1], zip(left, right)))


def score_words(engine, tokenizer, words):
    pending = sorted(words)
    contexts = [tokens(tokenizer, prompt) for prompt in PROMPTS]
    roots = list(engine.score([(context, [(len(context) - 1, [])]) for context in contexts]))
    known = {(context, i): float(p) for context, row in zip(contexts, roots) for i, p in enumerate(row)}
    for i in range(0, len(pending), 2048):
        chunk = pending[i:i + 2048]
        payloads = [tokenizer.encode_batch_fast([prompt + word for word in chunk], add_special_tokens=False)
                    for prompt in PROMPTS]
        paths = []
        for ctx, results in zip(contexts, payloads):
            for result in results:
                joint = tuple(result.ids)
                common = shared_prefix_size(ctx, joint)
                if common == 0:
                    raise ValueError("Prompt has no common tokenizer prefix")
                paths.append((joint, common))
                if common < len(ctx):
                    paths.append((ctx, common))
        edges = probability_edges(engine, paths, known)

        def score(ids, common):
            return sum((known if (ids[:j], ids[j]) in known else edges)[ids[:j], ids[j]]
                       for j in range(common, len(ids)))

        for offset, word in enumerate(chunk):
            row = []
            for context, payload in zip(contexts, payloads):
                sequence = tuple(payload[offset].ids)
                common = shared_prefix_size(context, sequence)
                row.append(score(sequence, common) - score(context, common))
            yield word, *row
        print(f"words {i + len(chunk)}/{len(pending)}", flush=True)


def calibrate(scores, anchors, targets, tokenizer):
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingRegressor

    words = sorted(anchors.keys() & scores.keys())
    wanted = sorted(targets)
    features = []
    for group in (words, wanted):
        matrix = []
        for start in range(0, len(group), 32768):
            chunk = group[start:start + 32768]
            a, b = np.array([scores[word] for word in chunk]).T
            lengths = np.array([max(1, len(row.ids))
                                for row in tokenizer.encode_batch_fast(chunk, add_special_tokens=False)])
            matrix.append(np.column_stack((a,b,np.logaddexp(a,b)-math.log(2),a-b,a/lengths,b/lengths,
                              [len(word) for word in chunk],lengths,
                              [any(ord(ch) < 128 for ch in word) for word in chunk])))
        features.append(np.concatenate(matrix))
    target = np.log1p([anchors[word] for word in words])
    pool = np.random.default_rng(42).permutation(len(words))
    valid, train = np.split(pool, [min(15000, len(pool)//5)])
    length = np.minimum(features[0][:,6], 6)
    scale = np.minimum(target.astype(int), 17)
    chosen = np.concatenate([train[(length[train] == n) & (scale[train] == k)][:4500]
                             for n in range(1, 7) for k in range(18)])
    model = HistGradientBoostingRegressor(max_iter=145, max_leaf_nodes=31, l2_regularization=.15,
                min_samples_leaf=40, learning_rate=.087, random_state=42, early_stopping=False)
    model.fit(features[0][chosen], target[chosen])
    fitted = model.predict(features[0][valid])
    stretch = np.clip(np.std(target[valid]) / max(float(np.std(fitted)), 1e-8), .9, 1.35)
    result = (model.predict(features[1]) - fitted.mean()) * stretch + target[valid].mean()
    return dict(zip(wanted, np.maximum(1, np.rint(np.expm1(np.clip(
                   result, 0, math.log1p(max(anchors.values())))))).astype(int), strict=True))


def distill(work):
    if DICT_OUTPUT.exists():
        raise FileExistsError(DICT_OUTPUT)
    tables = {name: (Path("raw") / name).read_bytes() for name in TABLES}
    original, anchors, seed = {}, {}, {}
    for name in FROST:
        for _, fields in rows(tables[f"{name}.dict.yaml"].decode("utf-8-sig")):
            if fields and len(fields) == 3 and fields[2].isdecimal():
                word, code, weight = fields[0], fields[1], int(fields[2])
                original.setdefault((word, code), weight)
                if weight:
                    anchors[word] = max(weight, anchors.get(word, 0))

    extensions = {}
    pending = set()
    for name in EXTENSIONS:
        filename = f"{name}.dict.yaml"
        for _, fields in rows((PUBLISHED_DICTS / filename).read_text(encoding="utf-8-sig")):
            if fields and len(fields) == 3 and fields[2].isdecimal():
                seed.setdefault((name, *fields[:2]), int(fields[2]))
        entries = extensions[name] = []
        for line, fields in rows(tables[filename].decode("utf-8-sig")):
            if fields is None:
                entries.append(line)
                continue
            word, code = fields[:2]
            if name == "zhwiktionary" and re.match(r"^m(?:\s|$)", code):
                continue
            weight = 0 if fields[2:] == ["0"] else original.get((word, code), seed.get((name, word, code)))
            entries.append((word, code, weight))
            if weight is None:
                pending.add(word)

    predicted = {}
    if pending:
        from tokenizers import Tokenizer

        if len(anchors) < 5:
            raise ValueError("白霜词库缺少有效原频")
        tokenizer = Tokenizer.from_file(os.environ["RIME_TOKENIZER"])
        with checked_logits(tokenizer, work / "logits.log") as backend:
            scores = {word: (a, b) for word, a, b in score_words(backend, tokenizer, anchors.keys() | pending)}
        predicted = calibrate(scores, anchors, pending, tokenizer)

    RESULT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RESULT) as temp:
        stage = Path(temp) / "cn_dicts"
        stage.mkdir()
        for name in FROST:
            filename = f"{name}.dict.yaml"
            (stage / filename).write_bytes(tables[filename])
        for name, entries in extensions.items():
            with (stage / f"{name}.dict.yaml").open("w", encoding="utf-8") as stream:
                for entry in entries:
                    if isinstance(entry, str):
                        stream.write(entry)
                    else:
                        word, code, weight = entry
                        if weight is None:
                            weight = predicted[word]
                        stream.write(f"{word}\t{code}\t{weight}\n")
        stage.rename(DICT_OUTPUT)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    with tempfile.TemporaryDirectory(prefix="rime-distill.") as directory:
        distill(Path(directory))
