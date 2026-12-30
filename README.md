# 大模型面试讲义 · 图解版

一份可以离线打开的交互式讲义。主线用同一个真实的开源模型 **Qwen3-VL-2B-Instruct**，对同一句话「一只小猫的叫声是“」和同一张猫的照片做前向计算，把中间张量直接画出来。主线依次讲语言模型、视觉语言模型、强化学习后训练和 Agent，再讲关键改进算法和训练与推理系统。VLA（视觉-语言-动作模型）和视频生成是两本独立的讲义。

每一张图都可以逐步播放。先把**一次**计算完整算给你看，再告诉你它被重复了多少次；主流做法讲透，历史上的奠基工作讲清楚为什么被取代。

**在线阅读**：https://tttt0831.github.io/llm-interview-notes/　｜　**English**：https://tttt0831.github.io/llm-interview-notes/en/

顶栏右侧的「EN / 中文」可在中英文之间切换，并停在同一章；版本号也在顶栏，首页的更新看板列出最近的改动。

## English

An interactive handbook for LLM / VLM interviews that works offline. It dissects one real open model, **Qwen3-VL-2B-Instruct**, by running a forward pass on one sentence and one photo and drawing the intermediate tensors. Every figure steps through one computation in full and then tells you how many times it repeats. It covers language models, VLMs, RL post-training, agents, key improvements, and training and inference systems, plus a component atlas, an in-browser Lab where you build and train a tiny model, and two standalone books on VLA and video generation.

Read it at https://tttt0831.github.io/llm-interview-notes/en/ and switch languages with “EN / 中文” in the top bar. The model's inputs are Chinese, so real-model data keeps the original Chinese tokens with English glosses.

## 目录

| 页面 | 内容 |
|---|---|
| [语言模型](index.html) | 封面；分词与 BPE、一层 Transformer、预训练与 SFT、KV 缓存与采样（第 1–4 章） |
| [视觉语言模型](vlm.html) | 切块、ViT、merger、分辨率、Qwen-VL 系列演进、VLM 训练、LLaVA / BLIP-2 Q-Former / Flamingo Perceiver Resampler / InternVL 等路线对照（第 5–10 章） |
| [强化学习](rl.html) | 策略梯度、RLHF 与 PPO、GRPO 及变体、DPO（第 11–14 章） |
| [Agent](agent.html) | 工具调用循环、MCP、RAG 与文本切块、上下文换页与编排、写操作与评测、Agent 开发与 Harness 工程、Agentic RL（第 15–21 章） |
| [改进算法](improve.html) | MHA → GQA → MLA、FlashAttention（含 FA2 / FA3 与 Flash-Decoding）、MoE（含重排、分组矩阵乘与专家并行通信）、循环 Transformer、思维链 CoT 与测试时计算、长上下文、投机解码、推理服务与量化 kernel（第 22–29 章） |
| [Infra](infra.html) | 单卡算子与 Roofline（矩阵乘分块、在线 softmax、算子融合、CUDA Graph）、显存账本与一个训练步、数据并行与 ZeRO / FSDP、张量与上下文并行、流水线与多维组合、训练框架与常用方法（DeepSpeed / FSDP / Megatron）、RL 训练系统（第 30–36 章） |
| [组件图鉴](components.html) | 附录：分词器、词嵌入、RoPE、归一化、注意力、前馈层、残差、输出头，以及切块嵌入、ViT、连接器等视觉组件的结构与性质；数据流图里的网络方块可直接点击跳转 |
| [试验台](lab.html) | 拖组件搭一个 8 维的小语言模型 / VLM，用唐诗和猫狗照片在浏览器里现场训练；看训练曲线、训练前后的矩阵与输出，以及漏装某个组件时的异常和原因 |
| [VLA](vla.html) | 以 π0 / π0.5 为主线：动作块、FAST、流匹配、部署与强化学习 |
| [视频生成](videogen.html) | 以 Wan2.1 / Wan2.2 为主线：视频 VAE、DiT、CFG 与图生视频、加速与验收 |

## 本地阅读

讲义和图解数据都内嵌在页面里，直接用浏览器打开 `index.html` 即可离线阅读。提交 Issue 和使用 giscus 评论区需要联网。

## 从源码构建

```bash
python _src/build.py               # 生成中英文全部页面：中文在仓库根目录，英文在 en/
python _src/build.py en lab        # 只生成指定语言的指定页面
python _src/i18n.py todo [过滤词]   # 列出图解脚本里还没有译文的中文字符串
python _src/check.py [--en] [@页面] # 可选：用本机 Edge 逐图逐步截图，检查横向溢出、文字溢出与控制台报错（需要 playwright）
```

| 目录 / 文件 | 说明 |
|---|---|
| `_src/chapters/` | 主线各章正文（HTML），文件名首位数字决定所在分页 |
| `_src/figs/` | 主线的图解脚本；`00_common.js` 为三本书共用的组件 |
| `_src/books/vla/`、`_src/books/videogen/` | 两本独立讲义的章节与图解 |
| `_src/data/` | 从模型提取的真实张量（JSON）与图片 |
| `_src/extract/` | 提取张量的脚本（需要本地运行模型） |
| `_src/engine.js`、`style.css`、`page.html` | 分步动画引擎、样式与页面模板 |
| `_src/site.json` | 站点配置：仓库地址、评论区、赞赏码 |
| `_src/changelog.json` | 版本号与更新内容，顶栏版本号和首页更新看板由它生成（中英文各一份） |
| `_src/en/` | 英文版：与中文同路径的章节 HTML（缺文件时回退中文并告警）；`strings/` 按脚本存放图解字符串的译文；`data.json` 为数据里中文短语的译文 |
| `_src/i18n.py` | 构建英文版时把图解脚本里的中文字符串替换成译文，也用于列出、合并待译条目 |

## 站点配置

`_src/site.json` 留空的项不会显示：

- `repo`：仓库地址，例如 `https://github.com/<用户名>/<仓库名>`。填写后，每章标题右侧出现「反馈本章」，点击会打开预填好章号的 Issue。
- `giscus`：在 [giscus.app](https://giscus.app/zh-CN) 按提示为仓库安装 giscus 应用、打开 Discussions，把页面给出的 `data-repo`、`data-repo-id`、`data-category`、`data-category-id` 填进来，每页末尾就会出现评论区。
- `donate`：赞赏码图片路径。

改完后重新运行 `python _src/build.py`。

## 数据与素材来源

- 张量与概率：Qwen3-VL-2B-Instruct（Apache-2.0）在 CPU 上的前向计算，与 transformers 官方实现逐项对照。
- RAG 一章的向量：bge-small-zh-v1.5（MIT）。
- 照片：猫「Tabby cat with blue eyes」（CC0），狗「Sunny the German Shepherd puppy (2009)」（公有领域），均来自 Wikimedia Commons。
- 示意数值、合成的训练曲线在各图注中注明。

## 反馈

发现错误或讲得不清楚的地方，欢迎点各章的「反馈本章」提交 Issue。链接会预填章节信息，并使用带有 `feedback` 标签的反馈模板。也可以在每页末尾用 GitHub 账号留言，或直接提 Pull Request。

## 支持

如果这份讲义对你有帮助，欢迎微信扫码赞赏，金额随意。

<img src="assets/donate-wechat.png" alt="微信赞赏码" width="200">

## 许可证

- 讲义内容（正文、图解、页面）采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans)：可以转载和改编，需署名、非商业使用、以相同方式共享。见 [LICENSE](LICENSE)。
- `_src/` 下的代码（`.js`、`.py`、`.css` 与页面模板）采用 MIT 许可证，见 [LICENSE-CODE](LICENSE-CODE)。
