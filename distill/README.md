# 更新中文词频

在 Enhanced 仓库根目录执行。需要 Linux、Python 3.12、`uv`、Qwen3.8-27B `UD-IQ4_XS` GGUF 和对应的 `tokenizer.json`。Python 依赖由 `uv` 隔离安装。

词频评分使用 `logits`，可直接复用 Linux 服务器上已编译的评分器。

从 [白霜上游](https://github.com/gaboolic/rime-frost/tree/master/cn_dicts) 直接获取三份词库，从 [custom-dict Release](https://github.com/qvshuo/rime-luna-pinyin-custom-dict/releases/tag/dictionaries) 获取另外四份。默认保留白霜原频，重算扩展词频，并将七份 YAML 导出到 `updated-cn-dicts/`。核对后可用这些文件更新 `cn_dicts/`。

```bash
(
  set -e
  test ! -e updated-cn-dicts || { echo 'updated-cn-dicts 已存在' >&2; exit 1; }
  work=$(mktemp -d /tmp/rime-distill.XXXXXXXX)
  trap 'rm -rf -- "$work"' EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  export TMPDIR="$work" UV_CACHE_DIR="$work/uv"

  mkdir "$work/raw"
  frost_url=https://raw.githubusercontent.com/gaboolic/rime-frost/master/cn_dicts
  dict_url=https://github.com/qvshuo/rime-luna-pinyin-custom-dict/releases/download/dictionaries
  for name in 8105 41448 base; do
    curl -fsSL "$frost_url/$name.dict.yaml" -o "$work/raw/$name.dict.yaml"
  done
  for name in buzzwords yuanshen zhwiki zhwiktionary; do
    curl -fsSL "$dict_url/$name.dict.yaml" -o "$work/raw/$name.dict.yaml"
  done

  uv run --no-python-downloads --script distill/distill.py \
    --raw "$work/raw" --model /path/to/Qwen.gguf --tokenizer /path/to/tokenizer.json \
    --binary /path/to/logits --output "$work/cn_dicts"

  mv -T --no-clobber -- "$work/cn_dicts" updated-cn-dicts
  test ! -d "$work/cn_dicts" || { echo 'updated-cn-dicts 已存在' >&2; exit 1; }
)
```

需要编译评分器时，在括号内、`uv run` 之前执行以下命令，并将 `--binary` 改为 `"$work/logits"`。使用同一版本的 llama.cpp 头文件和 CUDA 共享库。

```bash
c++ -O3 -std=c++17 -I "$LLAMA_INCLUDE" \
  distill/logits.cc -L "$LLAMA_LIB" -Wl,-rpath,"$LLAMA_LIB" -l:libllama.so -o "$work/logits"
```

增量更新加 `--seed cn_dicts`，复用同词同码的扩展词频。流程结束后自动清理下载的词库、概率缓存、日志和 `uv` 环境。如需跨次复用概率，传入 `--cache /path/to/cache`。
