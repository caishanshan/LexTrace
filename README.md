# LexTrace（法溯）

面向法律法规与企业制度的**可溯源、可评测、防幻觉** RAG 问答系统。

系统将文档按章节/条款切分为带 `doc_id / chapter / clause / page / effective_date` 元数据的文本块，经混合检索与重排后才交给 LLM 生成答案；模型只能引用本次召回结果中的 `chunk_id`，遇到低检索分数、证据不足或非法引用时自动拒答。

---

## 核心特性

- **条款级切分与元数据溯源**：按 `第X章` / `第X条` 及 Markdown 标题结构切分，长条款 450 字滑窗、60 字重叠，支持 MD / TXT / 文本型 PDF / DOCX。
- **双路召回 + 融合 + 重排**：中文双字滑窗 BM25（保留条款号特征）+ Chroma 向量召回，使用 RRF（`k=60`）融合候选，并在真实模式下通过 CrossEncoder 重排。
- **防幻觉与拒答机制**：约束 LLM 输出结构化 JSON，强校验 `citations` 是否全部属于召回的 `chunk_id`；检索分数低于阈值、模型标记 `insufficient=true` 或引用校验失败时统一拒答，并明确提示防提示词注入边界。
- **可靠的工程底座**：
  - SQLite 作为元数据唯一真相源，Chroma 与 BM25 索引可重建；
  - 内存级 BM25 索引缓存，入库时按 `doc_id` 精确失效并重建；
  - 细粒度锁保护索引与缓存读写，LLM HTTP 请求不持全局锁，避免高并发阻塞；
  - 入库先写 SQLite 再更新向量索引，降低孤儿向量风险；
  - 复用 `httpx.Client` 长连接并在 FastAPI `lifespan` 关闭时释放。
- **完整工程闭环**：FastAPI 后端 + Angular 19 前端 + SSE + 反馈入库 + Docker / Nginx 部署 + 评测脚本 + pytest / ruff。

---

## 系统架构

```mermaid
flowchart LR
    U[用户 / Angular 前端] -->|上传文档| I[ingestion.py<br/>条款级切分]
    I --> S[(SQLite<br/>元数据唯一来源)]
    I --> V[(Chroma 向量库)]
    I -.->|失效重建| B[内存 BM25 缓存]

    U -->|POST /chat| R[retrieval.py<br/>BM25 + 向量 + RRF + Rerank]
    B --> R
    V --> R
    R --> G[generation.py<br/>结构化 JSON + 引用校验]
    G -->|合法引用 / 拒答| U
    G --> L[LLM API<br/>OpenAI 兼容]
```

---

## 目录结构

```text
app/                 FastAPI 服务、文档切分、存储、混合检索、生成与校验
frontend/            Angular 19 + TypeScript 前端
evaluation/          评测集、评测脚本与结果报告
examples/            示例内部制度文档（internal_company_policies.md）
scripts/             法律法规语料下载与批量入库脚本
data/corpus/txt/     20 份中文法律法规语料文本
tests/               单元测试与 API 集成测试
deploy/              Nginx 反向代理配置
Dockerfile           多阶段构建（Angular 构建 + Python API）
compose.yaml         API + Nginx + 持久化卷
```

---

## 快速启动

### 1. 演示模式（无需下载模型或 API Key）

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
cp .env.example .env
uvicorn app.main:app --reload
```

> 若 macOS 提示 `externally-managed-environment` 或需要复用本机依赖，可使用：
> ```bash
> .venv-local/bin/python -m pip install --no-build-isolation -e '.[dev]'
> .venv-local/bin/python -m uvicorn app.main:app --reload
> ```

浏览器打开 <http://127.0.0.1:8000>，上传 `examples/internal_company_policies.md`。演示模式使用内存 BM25 返回原文摘录，适合快速验证上传、引用、拒答、反馈与 SSE 全链路。

### 2. 真实模型模式

```bash
pip install -e '.[rag]'
# 编辑 .env：APP_MODE=real，并填写 LLM_API_KEY
# 可通过 LLM_BASE_URL、LLM_MODEL 切换任何兼容 OpenAI Chat Completions 的服务
uvicorn app.main:app --reload
```

首次启动会加载 `BAAI/bge-small-zh-v1.5` 和 `BAAI/bge-reranker-base`。

### 3. 批量入库法律法规语料（可选）

```bash
python scripts/ingest_corpus.py
```

### 4. Docker 部署

```bash
cp .env.example .env
docker compose up --build
```

默认访问 <http://127.0.0.1:8080>。需要打包本地 embedding / reranker 依赖时执行：

```bash
INSTALL_RAG=true docker compose up --build
```

### 5. Angular 前端开发

```bash
cd frontend
npm install
npm start
```

开发服务器运行在 <http://localhost:4200>，通过 `proxy.conf.json` 将请求转发至 FastAPI 的 `8000` 端口。

---

## 测试与代码检查

```bash
pytest -v
ruff check .
```

---

## 评测

先运行 `python scripts/ingest_corpus.py` 入库法律法规语料（或上传 `examples/internal_company_policies.md` 使用默认评测集），再运行：

```bash
# 法律语料评测（Apple Silicon 建议使用小 batch 避免 MPS OOM）
EMBED_BATCH_SIZE=8 python -m evaluation.run \
  --dataset evaluation/legal_questions.jsonl \
  --output evaluation/results/legal_real_report.json
```

也可通过 `.env` 或环境变量设置 `MODEL_DEVICE=cpu` 指定推理设备；启动时仅对 Chroma 中缺失的 chunk 做增量向量化。

### 法律语料消融对比（40 题 / 3,213 条 chunk）

评测集 [evaluation/legal_questions.jsonl](./evaluation/legal_questions.jsonl) 包含 32 条可回答题（精准条款定位、口语化改写、跨法规易混淆）和 8 条应拒答题（境外法规与无关问题）：

| 方案 | Hit@5 | MRR@5 | 无答案拒答率 | 误拒答率 |
| :--- | :---: | :---: | :---: | :---: |
| `demo`（纯 BM25 基线） | `96.88%` | `92.97%` | `50.00%` (4/8) | `6.25%` (2/32) |
| `vector`（纯向量） | `96.88%` | `84.11%` | — | — |
| `hybrid`（BM25 + 向量 + RRF） | `96.88%` | `85.42%` | — | — |
| `rerank`（Hybrid + CrossEncoder） | `96.88%` | **`91.25%`** | **`100.00%` (8/8)** | **`0.00%` (0/32)** |

- **端到端性能与用量（`real` 模式）**：平均延迟 `4,335.7 ms`（P95 `8,084.24 ms`），平均 `1,469.92` tokens/次，`service_errors = 0`。
- **关键观察**：
  - `Hit@5` 相同但 `MRR@5` 拉开了差距：从纯向量 `0.841` → RRF 融合 `0.854` → CrossEncoder 重排 `0.913`（**+7.14 个百分点**）。
  - 纯 BM25 容易被“隐私 / 罚款 / 劳动”等共享词误触发，导致境外法规题拒答率仅 `50%`；真实模式结合重排阈值与 LLM 判定后，无答案拒答率提升至 `100%`，误拒答率为 `0%`。

### 典型 Bad Case 分析

- **问题**：`大数据杀熟在法律上有没有被禁止？`（口语化改写）
- **预期来源**：`personal_information_protection_law.txt` 第二十四条（“不得对个人在交易价格等交易条件上实行不合理的差别待遇”）
- **实际召回**：`network_data_security_regulation.txt` 第四十六条（`vector / hybrid / rerank` 均未命中预期）
- **根因与改进方向**：法条正文不出现“大数据杀熟”这一俗称，存在口语与法律术语间的 vocabulary mismatch，后续可通过 Query 改写 / 术语扩展或父子条款上下文进一步优化。

报告同时保留 `human_faithfulness` 人工标注字段，避免把模型自报置信度当作答案忠实度。

---

## 当前边界与后续计划

当前为单机可溯源 RAG 框架，暂未实现登录与权限隔离、扫描件 OCR、异步任务队列以及真正的 LLM token 流式输出。后续迭代计划：

1. 落地父子条款上下文 + 元数据预过滤，或针对口语化 Bad Case 引入 Query 改写 / 术语扩展；
2. 增强前端引用定位与原文高亮展示；
3. 引入自动化 `faithfulness` 评测（如 RAGAS）并与人工抽检结果对齐。
