# 构建中文词库和语法模型

在 Enhanced 仓库根目录执行。需要 Linux、Python 3.12、`uv`、Qwen3.8-27B `UD-IQ4_XS` GGUF、对应的 `tokenizer.json` 和已编译的 `logits`。准备 [Tatoeba 普通话句子导出](https://tatoeba.org/en/downloads) 作为取样前文，使用三列 TSV 的 `.bz2` 压缩文件。

两步共用一个 `/tmp/rime-distill.*` 工作目录。白霜词库直接从上游下载并保留原频，其他四份从 custom-dict 下载。扩展词库默认沿用仓库 `cn_dicts/` 中同表、同词、同码的词频，只为需要新权重的条目评分。随后用生成的词库构建候选 `enhanced.gram`。

```bash
(
  set -e
  repo=$PWD
  output=$repo/rime-build-output
  test ! -e "$output" || { echo "$output 已存在" >&2; exit 1; }
  work=$(mktemp -d /tmp/rime-distill.XXXXXXXX)
  trap 'rm -rf -- "$work"' EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  export TMPDIR="$work" UV_CACHE_DIR="$work/uv"

  export RIME_MODEL=/path/to/Qwen.gguf
  export RIME_TOKENIZER=/path/to/tokenizer.json
  export RIME_LOGITS=/path/to/logits
  export RIME_SENTENCES=/path/to/cmn_sentences.tsv.bz2
  cd "$work"

  mkdir raw
  frost_url=https://raw.githubusercontent.com/gaboolic/rime-frost/master/cn_dicts
  dict_url=https://github.com/qvshuo/rime-luna-pinyin-custom-dict/releases/download/dictionaries
  for name in 8105 41448 base; do
    curl -fsSL "$frost_url/$name.dict.yaml" -o "raw/$name.dict.yaml"
  done
  for name in buzzwords yuanshen zhwiki zhwiktionary; do
    curl -fsSL "$dict_url/$name.dict.yaml" -o "raw/$name.dict.yaml"
  done

  base=https://raw.githubusercontent.com/mizorewww/rime-qwen-freq/eb43219a68dd5b46cb6726beaf1fb6c302c7a7d8/tools
  curl -fsSL "$base/gram_tool.cc" -o gram_tool.cc
  curl -fsSL "$base/darts.h" -o darts.h
  c++ -O3 -std=c++17 gram_tool.cc -o gram_tool

  uv run --no-python-downloads --script "$repo/distill/distill.py"
  uv run --no-python-downloads --script "$repo/distill/grammar.py"

  mv -T --no-clobber -- "$work/result" "$output"
  test ! -d "$work/result" || { echo "$output 已存在" >&2; exit 1; }
)
```

两步都成功后，`rime-build-output/` 包含 `cn_dicts/` 和 `enhanced.gram`。中间下载、日志、编译工具和 `uv` 环境随临时目录清理。评测候选产物后再替换现用文件。

- **只构建语法模型**：跳过词库下载和 `distill.py`。语法脚本找不到本次生成的 `result/cn_dicts/` 时，会读取仓库里的 `cn_dicts/`。语法构建使用权重至少为 500 的一至四字词，输出不超过 70,661,164 字节。
- **编译评分器**：没有现成 `logits` 时，进入临时目录后、运行 Python 脚本前执行以下命令。头文件和 CUDA 共享库须来自同一个 llama.cpp 版本。

```bash
export RIME_LOGITS="$work/logits"
c++ -O3 -std=c++17 -I "$LLAMA_INCLUDE" \
  "$repo/distill/logits.cc" -L "$LLAMA_LIB" -Wl,-rpath,"$LLAMA_LIB" -l:libllama.so -o "$RIME_LOGITS"
```
