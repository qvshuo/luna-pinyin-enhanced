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
