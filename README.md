# 安静的 RIME 自定义方案

## 特性

- **传承经典**：基于拼音输入方案 `luna_pinyin` 构建；
- **优质词库**：精选 [白霜拼音](https://github.com/gaboolic/rime-frost) 与 [fcitx5-pinyin-zhwiki](https://github.com/felixonmars/fcitx5-pinyin-zhwiki) 的核心词库；
- **英文输入**：集成 [雾凇拼音](https://github.com/iDvel/rime-ice) 的 `melt_eng`，支持中英混输；
- **日文扩展**：集成 [rime-japanese](https://github.com/gkovacs/rime-japanese)，支持日文输入；
- **自定词库**：引入 [rime-luna-pinyin-custom-dict](https://github.com/qvshuo/rime-luna-pinyin-custom-dict)，补充搜狗网络热门新词与原神词库；
- **语言模型**：使用 Qwen 蒸馏的 `enhanced.gram` 优化中文候选排序。白霜词库保留原频，维基、网络流行新词和原神词库使用 Qwen 词频。

## 使用

1. 从 [发布页面](https://github.com/qvshuo/luna-pinyin-enhanced/releases/latest) 下载并解压 `luna-pinyin-enhanced.zip`，或克隆仓库：

   ```bash
   git clone --depth=1 https://github.com/qvshuo/luna-pinyin-enhanced.git
   ```

2. 将 `luna-pinyin-enhanced` 目录里的方案文件覆盖至对应平台的 RIME 用户文件夹，然后重新部署。

   - **鼠鬚管 Squirrel (macOS)**：`~/Library/Rime`
   - **小狼毫 Weasel (Windows)**：`%APPDATA%\Rime`
   - **中州韻 ibus-rime (Linux)**：`~/.config/ibus/rime`

## 更新中文词频

使用 Linux、`uv`、Qwen3.8-27B `UD-IQ4_XS` GGUF 及对应的 `tokenizer.json`。脚本由 `uv` 管理 Python 3.12 和依赖。

词频评分使用 `logits`，可直接复用 Linux 服务器上已编译的评分器。

从 [custom-dict Release](https://github.com/qvshuo/rime-luna-pinyin-custom-dict/releases/tag/dictionaries) 下载白霜、新词、原神、维基百科和维基词典的七个 YAML 文件，放入 `raw/`。

```bash
(
  set -e
  test ! -e updated-cn-dicts || { echo 'updated-cn-dicts 已存在' >&2; exit 1; }
  work=$(mktemp -d /tmp/rime-distill.XXXXXXXX)
  trap 'rm -rf -- "$work"' EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  export TMPDIR="$work" UV_CACHE_DIR="$work/uv"

  uv run --no-python-downloads --script distill/distill.py \
    --raw raw --model /path/to/Qwen.gguf --tokenizer /path/to/tokenizer.json \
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

服务器需有 Python 3.12。增量更新加 `--seed cn_dicts`。默认每次结束都清理概率缓存、日志和 `uv` 环境。如需跨次复用概率，显式传入 `--cache /path/to/cache`。
