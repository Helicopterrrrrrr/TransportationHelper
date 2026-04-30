# RAG 向量数据库构建说明

本目录提供基于 `LangChain + ChromaDB + bge-small-zh-v1.5` 的向量库构建脚本，用于把项目根目录下的 `docs/` Markdown 文档构建为本地 ChromaDB。

## 默认输入输出

所有默认路径都相对项目根目录：

- 知识库文档：`docs/`
- 向量数据库：`data/chroma_db/`
- 模型缓存：`data/model_cache/bge-small-zh-v1.5/`

## 安装依赖

```bash
python -m pip install -r embedding/requirements-rag-vector-db.txt
```

## 构建向量数据库

在项目根目录运行：

```bash
python embedding/build_vector_db.py --rebuild
```

也可以显式指定路径：

```bash
python embedding/build_vector_db.py \
  --docs-dir docs \
  --persist-dir data/chroma_db \
  --cache-dir data/model_cache \
  --local-model-dir data/model_cache/bge-small-zh-v1.5 \
  --rebuild
```

## 说明

- 脚本会先按 Markdown 标题层级切分，再对超长块进行递归字符切分。
- 每个 chunk 会携带 `source_name`、`document_name`、`relative_source` 等元数据。
- query 向量化默认添加中文检索指令，需与运行时 `.env` 中的 `EMBEDDING_QUERY_INSTRUCTION` 保持一致。
