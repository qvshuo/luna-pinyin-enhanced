# 构建中文词库和语法模型

本目录提供 Linux 下的构建参考实现。用 `uv run --script` 运行 Python 脚本，`uv` 会根据脚本声明准备 Python 3.12 和依赖。

## 词频

在构建目录下创建 `raw/`，按下表放入上游词库。维基词库文件名如带日期，保存时去掉日期后缀。

| 来源 | `raw/` 中的文件 |
| --- | --- |
| [白霜拼音](https://github.com/gaboolic/rime-frost/tree/master/cn_dicts) | `8105.dict.yaml`、`41448.dict.yaml`、`base.dict.yaml` |
| [中文维基词库](https://github.com/felixonmars/fcitx5-pinyin-zhwiki/releases) | `zhwiki.dict.yaml`、`zhwiktionary.dict.yaml` |
| [朙月拼音自定词库](https://github.com/qvshuo/rime-luna-pinyin-custom-dict/releases/tag/dictionaries) | `buzzwords.dict.yaml`、`yuanshen.dict.yaml` |

准备 Qwen GGUF（例如 Qwen 3.8 27B）、配套的 `tokenizer.json` 和 `logits` 评分器。将示例中的路径替换为实际路径，在构建目录执行。评分器也可以[从源码编译](#编译评分器)。

```bash
repo=/path/to/luna-pinyin-enhanced
export RIME_MODEL=/path/to/Qwen.gguf
export RIME_TOKENIZER=/path/to/tokenizer.json
export RIME_LOGITS=/path/to/logits

uv run --script "$repo/tools/word_frequency.py"
```

输出位于 `result/cn_dicts/`。脚本保留白霜原频，扩展词条优先沿用同词同码的原频，其余词条用模型评分并以白霜词频为基准校准权重。

## 语法模型

在同一构建目录继续，保留上一步的模型和评分器设置。准备 bzip2 压缩的三列 TSV（句子 ID、语言代码 `cmn`、句子），例如 [Tatoeba 的普通话周度导出](https://tatoeba.org/en/downloads)。

将编译好的 `gram_tool` 放在构建目录，或按下例编译。 [上游源码](https://github.com/mizorewww/rime-qwen-freq/tree/eb43219a68dd5b46cb6726beaf1fb6c302c7a7d8/tools)

```bash
export RIME_SENTENCES=/path/to/cmn_sentences.tsv.bz2
gram_src=https://raw.githubusercontent.com/mizorewww/rime-qwen-freq/eb43219a68dd5b46cb6726beaf1fb6c302c7a7d8/tools
curl -fsSLO "$gram_src/gram_tool.cc"
curl -fsSLO "$gram_src/darts.h"
c++ -O3 -std=c++17 gram_tool.cc -o gram_tool

uv run --script "$repo/tools/grammar.py"
```

脚本使用 `result/cn_dicts/` 中的词库和模型概率筛选词语搭配，生成 `result/enhanced.gram`。可在 Rime 中评测生成的词库和语法模型后再替换现用产物。

## 编译评分器

需要自行编译 `logits` 时，使用同一版本的 llama.cpp 头文件和共享库，并将下列路径替换为实际路径。

```bash
LLAMA_INCLUDE=/path/to/llama/include
LLAMA_LIB=/path/to/llama/lib

c++ -O3 -std=c++17 -I "$LLAMA_INCLUDE" "$repo/tools/logits.cc" \
  -L "$LLAMA_LIB" -Wl,-rpath,"$LLAMA_LIB" -l:libllama.so -o "$RIME_LOGITS"
```
