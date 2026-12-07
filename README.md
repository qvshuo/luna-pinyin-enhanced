# 安静的 RIME 自定义方案

## 特性

- **传承经典**：以朙月拼音 `luna_pinyin` 为基础；
- **优质词库**：整合 [白霜拼音](https://github.com/gaboolic/rime-frost) 和 [中文维基词库](https://github.com/felixonmars/fcitx5-pinyin-zhwiki)，并通过 [自定词库](https://github.com/qvshuo/rime-luna-pinyin-custom-dict) 补充网络流行新词和原神词汇；
- **英文输入**：集成 [雾凇拼音](https://github.com/iDvel/rime-ice) 的 `melt_eng`，支持中英混输；
- **日文扩展**：集成 [rime-japanese](https://github.com/gkovacs/rime-japanese)，支持日文输入；
- **日期时间**：输入 `vrq`、`vsj`、`vxq` 选择当前日期、时间和星期；
- **语言模型**：使用从 Qwen 3.8 27B 蒸馏得到的语法模型 `enhanced.gram` 优化中文候选排序。

## 使用

1. 从 [Releases](https://github.com/qvshuo/luna-pinyin-enhanced/releases) 下载最新版方案压缩包并解压；

2. 将解压后 `luna-pinyin-enhanced` 文件夹里的方案文件复制到对应平台的 Rime 用户目录，覆盖同名文件后重新部署。

   - **鼠鬚管 Squirrel (macOS)**：`~/Library/Rime`
   - **小狼毫 Weasel (Windows)**：`%APPDATA%\Rime`
   - **中州韻 ibus-rime (Linux)**：`~/.config/ibus/rime`

## 致谢

中文词频校准和语法模型蒸馏参考了 [rime-qwen-freq](https://github.com/mizorewww/rime-qwen-freq) 的思路，详见[构建说明](tools/README.md)。
