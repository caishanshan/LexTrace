# 可溯源知识库问答

根据《AI应用作品落地方案.md》生成的最小可演示代码框架。项目把文档转成带 `doc_id / chapter / clause / page / effective_date` 的片段，经过检索后才生成答案；模型只能引用检索结果中的 `chunk_id`，引用校验失败或检索分数低时自动拒答。

## 快速启动（演示模式）

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
cp .env.example .env
uvicorn app.main:app --reload
```

如果 macOS 提示 `externally-managed-environment`，说明命令跑在系统 Python；如果当前网络无法访问 PyPI，构建阶段可能出现 `subprocess-exited-with-error`。本机已有依赖时可使用：

```bash
python3 -m venv --system-site-packages .venv-local
.venv-local/bin/python -m pip install --no-build-isolation -e .
.venv-local/bin/python -m uvicorn app.main:app --reload
```

网络正常的机器仍建议使用普通 `.venv`，不要把 `--break-system-packages` 用在系统 Python 上。

打开 <http://127.0.0.1:8000>，上传 `examples/示例内部制度.md`。演示模式不下载模型、不调用外部 LLM，会用 BM25 找到片段并返回原文摘录，适合验证上传、引用、拒答、反馈和 SSE 链路。

## 模型模式

安装本地向量与重排依赖：

```bash
pip install -e '.[rag]'
# 编辑 .env：APP_MODE=real，填写 LLM_API_KEY
uvicorn app.main:app --reload
```

首次启动会加载 `bge-small-zh-v1.5` 和 `bge-reranker-base`，模型文件较大。LLM 接口采用兼容 OpenAI Chat Completions 的 API；可通过 `LLM_BASE_URL`、`LLM_MODEL` 替换提供商。

## Docker

```bash
cp .env.example .env
docker compose up --build
```

默认映射到 `http://127.0.0.1:8080`。需要本地 embedding/reranker 时使用 `INSTALL_RAG=true docker compose up --build`，首次构建和模型下载会更慢。

## 评测

评测集包含 25 条可回答问题和 5 条应拒答问题。先将示例文档上传，再运行：

```bash
python -m evaluation.run
```

结果保存到 `evaluation/results/report.json`。`hit_rate` 是检索命中率，`unanswerable_refusal_rate` 是无答案问题的拒答率；忠实度留给人工标注，避免把模型自报分数当作事实。真实模式可对比 `vector / hybrid / rerank` 三种召回方案。

## 目录

```text
app/                 FastAPI、入库、检索、生成、存储
frontend/             Angular standalone + TypeScript 前端
evaluation/           评测集与评测脚本
examples/              虚构示例制度
deploy/                Nginx 配置
Dockerfile             单容器 API
compose.yaml           API + Nginx + 持久化卷
```

## Angular 前端开发

```bash
cd frontend
npm install
npm start
```

开发服务器默认运行在 `http://localhost:4200`，通过 `proxy.conf.json` 将 `/api` 转发到 FastAPI 的 `8000` 端口。生产构建使用 `npm run build`，Dockerfile 会自动编译 Angular 并将构建结果交给 FastAPI 托管。

## 当前边界

这是单机框架：暂未实现登录/权限隔离、OCR、异步任务队列和真正的流式 token 生成。生产化时应将 SQLite/Chroma 替换为带权限过滤的 PostgreSQL + pgvector 或 Milvus，并增加审计日志、缓存和异步入库。
