# 出行规则 RAG 问答系统

一个面向交通出行规则的中文 RAG 问答项目，支持航司、铁路、行李运输、退改签等知识库问答。后端使用 `FastAPI + LangChain + ChromaDB + DeepSeek API`，向量化使用本地 `bge-small-zh-v1.5` 模型，前端为原生 `HTML/CSS/JavaScript` 暗色聊天页面。

## 功能特性

- 本地 ChromaDB 知识库检索。
- 本地 BGE embedding，减少在线 embedding 依赖。
- 原始 query + HyDE query 混合检索，并对结果去重合并。
- top-k 检索、相关度阈值过滤、低置信度回退 DeepSeek 自身能力回答。
- 流式输出，前端逐步显示模型回复。
- Markdown 渲染与知识库来源文档标签。
- 暗色 ChatGPT 风格前端页面。

## 项目结构

```text
.
├── app/                    # FastAPI 后端与 RAG 服务
│   ├── config.py           # 环境变量配置
│   ├── embeddings.py       # 本地 embedding 适配器
│   ├── main.py             # API 入口
│   └── rag.py              # 检索、HyDE、回退与生成逻辑
├── static/                 # 原生前端页面
├── docs/                   # Markdown 知识库源文档
├── embedding/              # 向量库构建脚本
├── data/                   # 本地向量库与模型缓存，默认不提交
├── .env.example            # 环境变量示例
├── requirements.txt        # 运行服务依赖
└── README.md
```


## 环境要求

- Python 3.10+
- 可用的 DeepSeek API Key
- 本地 embedding 模型目录：

```text
data/model_cache/bge-small-zh-v1.5/
```

- 本地 ChromaDB 目录：

```text
data/chroma_db/
```

如果仓库不上传 `data/`，需要在部署环境中重新下载模型并构建向量库。配置中的相对路径会按项目根目录解析，因此无需写本机绝对路径。

## 安装依赖

建议使用虚拟环境或 Conda 环境：

```powershell
python -m pip install -r requirements.txt
```

确认当前解释器已经安装本地 embedding 依赖：

```powershell
python -c "import sys, torch, sentence_transformers; print(sys.executable)"
```

启动服务时也要使用同一个 `python`。如果你使用 Conda 或虚拟环境，请先激活对应环境，再运行安装和启动命令。

## 配置环境变量

复制示例文件：

```powershell
Copy-Item .env.example .env
```

编辑 `.env`，填写自己的 DeepSeek API Key：

```env
DEEPSEEK_API_KEY=replace-with-your-deepseek-api-key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-pro
DEEPSEEK_TEMPERATURE=0.5

CHROMA_PERSIST_DIR=./data/chroma_db
CHROMA_COLLECTION_NAME=rag_knowledge_base

EMBEDDING_PROVIDER=local
EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5
EMBEDDING_MODEL_DIR=./data/model_cache/bge-small-zh-v1.5
EMBEDDING_QUERY_INSTRUCTION=为这个句子生成表示以用于检索相关文章：

RETRIEVER_K=5
RETRIEVER_MAX_K=20
RETRIEVAL_MIN_RELEVANCE_SCORE=0.50
RETRIEVAL_MIN_ACCEPTED_DOCS=2
RAG_ENABLED=true
DEEPSEEK_FALLBACK_ENABLED=true
HYDE_ENABLED=true
MAX_HISTORY_TURNS=6
```

运行时代码会从项目根目录的 `.env` 读取 `DEEPSEEK_API_KEY`。如果系统环境变量中已经设置了同名变量，则系统环境变量优先，`.env` 不会覆盖它。

## 准备向量库

如果已经有可用的 ChromaDB 和模型缓存，放到以下位置即可：

```text
data/chroma_db/
data/model_cache/bge-small-zh-v1.5/
```

如果需要重新构建向量库，安装构建依赖：

```powershell
python -m pip install -r embedding/requirements-rag-vector-db.txt
```

然后根据实际路径运行构建脚本，例如：

```powershell
python embedding/build_vector_db.py `
  --docs-dir docs `
  --persist-dir data/chroma_db `
  --cache-dir data/model_cache `
  --local-model-dir data/model_cache/bge-small-zh-v1.5 `
  --rebuild
```

构建完成后会生成：

```text
data/chroma_db/build_manifest.json
```

## 启动服务

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

浏览器访问：

```text
http://127.0.0.1:8000
```

## API

健康检查：

```http
GET /api/health
```

普通问答：

```http
POST /api/chat
Content-Type: application/json

{
  "question": "飞机上能带充电宝吗？",
  "history": []
}
```

流式问答：

```http
POST /api/chat/stream
Content-Type: application/json

{
  "question": "铁路儿童票怎么买？",
  "history": []
}
```

`/api/chat/stream` 返回 NDJSON，每一行是一个事件：

```json
{"type":"start","retrieval_mode":"knowledge_base","hyde_used":true}
{"type":"token","content":"..."}
{"type":"done","answer":"...","sources":[...],"retrieval_mode":"knowledge_base","hyde_used":true}
```

## 检索策略

当前检索流程：

1. 使用原始问题检索 ChromaDB。
2. 启用 HyDE 时，先让 DeepSeek 生成假想答案，再用 HyDE query 检索 ChromaDB。
3. 合并两路候选文档，按来源和 chunk 去重。
4. 保留每个候选的最高相关度分数。
5. 按相关度排序，过滤低于 `RETRIEVAL_MIN_RELEVANCE_SCORE` 的片段。
6. 达标片段数量少于 `RETRIEVAL_MIN_ACCEPTED_DOCS` 时，回退到 DeepSeek 自身能力回答。

如果希望完全跳过知识库检索，直接调用 DeepSeek API 回答，可以设置：

```env
RAG_ENABLED=false
```

此时系统不会加载本地 ChromaDB 或 embedding 模型，回答结果中也不会返回知识库来源。

## 常用调参

- `RETRIEVER_K`：默认进入 RAG 上下文的最大片段数。
- `RETRIEVER_MAX_K`：接口允许的 top-k 上限。
- `RETRIEVAL_MIN_RELEVANCE_SCORE`：相关度阈值，越高越保守。
- `RETRIEVAL_MIN_ACCEPTED_DOCS`：最少达标片段数量，不足则回退。
- `RAG_ENABLED`：是否启用知识库检索。设为 `false` 时直接调用 DeepSeek。
- `HYDE_ENABLED`：是否启用 HyDE 混合检索。
- `DEEPSEEK_FALLBACK_ENABLED`：知识库低置信度时是否允许模型自行回答。

## 常见问题

### Local embedding mode requires torch and sentence-transformers

这个错误表示启动服务的 Python 环境没有安装本地 embedding 依赖。请用启动服务的同一个解释器安装依赖：

```powershell
python -m pip install -r requirements.txt
```

如果你有多个 Python/Conda 环境，先检查当前解释器：

```powershell
python -c "import sys; print(sys.executable)"
```

然后重新启动服务。

## 上传前检查

不要提交真实密钥。项目已通过 `.gitignore` 忽略 `.env`、本地向量库、模型缓存和日志文件。如果 `.env` 曾经被 Git 跟踪过，需要先从索引中移除，但保留本地文件：

```powershell
git rm --cached .env
```

敏感信息扫描：

```powershell
rg -n --hidden --no-ignore "sk-[A-Za-z0-9_-]+|OPENAI_API_KEY|DEEPSEEK_API_KEY=.*sk-" .
```

后端语法检查：

```powershell
python -m py_compile app/rag.py app/main.py app/config.py
```

前端语法检查：

```powershell
node --check static/app.js
```
