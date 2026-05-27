# StudyMate Memory Agent

StudyMate 是一个面向大学生课程学习场景的个性化学习伴随智能体。项目基于 OpenAI-compatible API、SQLite、Chroma 和 sentence-transformers，实现短期记忆与长期记忆结合的本地命令行聊天系统。

系统重点不是简单调用大模型，而是在大模型外部增加可持久化、可检索、可评测的记忆机制，使学习助手能够在跨会话场景下记住用户的学习偏好、知识薄弱点、阶段目标和重要学习事件。

## Features

- 支持 DeepSeek / OpenAI / 通义千问等 OpenAI-compatible Chat Completions API
- SQLite 保存历史对话和结构化用户画像记忆
- Chroma 保存非结构化向量记忆，并支持语义召回
- sentence-transformers 生成中文 embedding，默认模型为 `BAAI/bge-small-zh-v1.5`
- 支持 `no_memory`、`short_memory`、`long_memory` 三种回答模式
- 支持 LLM 记忆抽取和关键词规则兜底
- 内置模拟长期对话数据和批量评测脚本
- 可生成评测柱状图、雷达图和记忆命中率图

## Project Structure

```text
studymate-memory-agent/
├── app.py
├── config.py
├── requirements.txt
├── .env.example
├── data/
│   ├── simulated_dialogues.json
│   ├── test_questions.json
│   └── eval_annotations.csv
├── memory/
│   ├── sqlite_store.py
│   ├── vector_store.py
│   ├── memory_extractor.py
│   └── memory_manager.py
├── llm/
│   └── api_client.py
├── prompts/
│   ├── system_prompt.txt
│   ├── memory_extract_prompt.txt
│   └── answer_prompt.txt
├── evaluation/
│   ├── run_eval.py
│   ├── plot_eval.py
│   └── metrics.py
├── scripts/
│   ├── init_db.py
│   ├── seed_memory.py
│   └── reset_data.py
└── outputs/
    └── screenshots/
```

## Installation

Python 版本建议使用 3.10 或更高版本。

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

如果 PyPI 访问较慢，可以使用清华源：

```powershell
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
```

## Configuration

复制示例配置文件：

```powershell
copy .env.example .env
```

编辑 `.env`：

```env
DEEPSEEK_API_KEY=your_deepseek_api_key_here
OPENAI_BASE_URL=https://api.deepseek.com
OPENAI_MODEL=deepseek-v4-flash

EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5
DEFAULT_USER_ID=demo_student
```

说明：

- `DEEPSEEK_API_KEY`：DeepSeek API Key，也可以改用 `OPENAI_API_KEY`
- `OPENAI_BASE_URL`：OpenAI-compatible API 地址
- `OPENAI_MODEL`：模型名称，按你的服务商控制台填写
- `EMBEDDING_MODEL`：中文向量模型，默认使用 `BAAI/bge-small-zh-v1.5`
- `DEFAULT_USER_ID`：默认演示用户 ID

## Quick Start

初始化数据库：

```powershell
python scripts/init_db.py
```

导入模拟长期记忆数据：

```powershell
python scripts/seed_memory.py
```

启动本地命令行聊天：

```powershell
python app.py
```

也可以启动时指定模式：

```powershell
python app.py --mode no
python app.py --mode short
python app.py --mode long
```

启动时自动导入模拟数据：

```powershell
python app.py --seed --mode long
```

## Chat Commands

进入聊天后可输入：

```text
/help        查看帮助
/mode no     切换到无记忆模式
/mode short  切换到短期记忆模式
/mode long   切换到长期记忆模式
/profile     查看当前用户长期画像
/seed        导入模拟数据
/clear       清空当前用户数据
/exit        退出
```

## Memory Modes

### no_memory

无记忆模式只使用用户当前问题生成回答，用来模拟普通单轮问答系统。

### short_memory

短期记忆模式会读取最近若干轮对话，用来保持当前会话连贯性。

### long_memory

长期记忆模式会同时使用：

- 最近对话上下文
- SQLite 中的结构化用户画像
- Chroma 召回的 top-5 相关历史记忆

该模式用于展示个性化学习陪伴效果。

## Evaluation

运行批量评测：

```powershell
python evaluation/run_eval.py
```

脚本会读取 `data/test_questions.json`，分别在三种记忆模式下生成回答，并保存到：

```text
outputs/eval_results.csv
```

生成评测图表：

```powershell
python evaluation/plot_eval.py
```

输出位置：

```text
outputs/eval_charts/
├── mode_overall_score.png
├── memory_hit_rate.png
├── mode_radar.png
├── scored_eval_results.csv
└── mode_summary.csv
```

如果填写了 `data/eval_annotations.csv` 中的人工评分，图表会优先使用人工评分；否则脚本会根据记忆命中情况生成启发式演示分数。

## Demo Questions

可以用下面的问题观察三种模式的差异：

```text
请你给我讲一下动态规划，我应该怎么入门？
```

```text
请按照我喜欢的方式讲一下动态规划的核心思想，不要一上来给大段代码。
```

```text
我最近要读多模态学习论文，你能按我之前希望的结构帮我解读一下注意力机制吗？
```

```text
以后你给我讲论文时，先帮我列出论文解决的问题，再讲方法细节。
```

## Notes

- `.env`、SQLite 数据库、Chroma 向量库、模型缓存、日志和评测输出已被 `.gitignore` 排除，不建议提交到 GitHub。
- 首次运行向量记忆相关功能时，sentence-transformers 会下载 embedding 模型，耗时取决于网络环境。
- 当前版本是课程设计和个人项目级原型，重点展示长期记忆机制，不包含生产级隐私保护和权限管理。
