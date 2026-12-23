# 🦖 数学小侦探 · 冒险岛（Math Student Agent）

一个基于 **LangGraph + Harness 工程思想** 打造的小学数学趣味辅导 Agent（当前内置三年级应用题专题，模块化支持扩展四、五、六年级）。

## 核心特性
- **确定性数学验算与智能判题**（`math_tools.py`）：基于 Python `ast` 安全求值，出题自动验算、答题自动区分“算术粗心”与“题意理解偏差”，杜绝大模型算错数。
- **轻量 RAG 知识库与防超纲红线**（`knowledge/grade3.json` + `retriever.py`）：内置三年级 6 大应用题专题（倍数、归一归总、两步乘加减、移多补少、周长、时间）与防超纲约束（严禁方程），新增 `grade4.json` 即可无缝升级年级。
- **LangGraph 双状态图**（`agent.py`）：
  - 出题反思自检环：查知识库 → 出趣味故事题 → Python 验算 → 不通过自动打回重出（≤3 次）+ 经典母题兜底；
  - 零延迟交互辅导环：出题时预计算专属夸奖、3 级不剧透线索、关键词高亮、拆步选择题与确定性彩色 SVG 线段图，提交答案毫秒级秒回。
- **SQLite 错题本与自适应“复仇出题”**（`memory.py`）：记录星星、连击、称号与专题掌握度，自动归纳错题并生成同类变式题攻克薄弱环节。
- **趣味网页端 + 家长悄悄看**（`server.py` + `static/index.html`）：支持恐龙/太空/面包店/动物运动会四大主题、撒花动画、🔍划重点 / 🎨画图看 / 🧩拆一步 魔法按钮，以及家长学情看板。

## 快速启动
1. 复制环境变量模板并填入你的 DeepSeek API Key：
   ```bash
   cp .env.example .env
   ```
2. 安装依赖（Python 3.11+）：
   ```bash
   pip install langgraph langchain-openai fastapi uvicorn python-dotenv pydantic
   ```
3. 启动服务并在浏览器打开 `http://127.0.0.1:8000`：
   ```bash
   python3 server.py
   ```
