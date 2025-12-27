# Semantic Chunking RAG System

基于 **"先 Embedding 再 Chunking"** 的高级语义分块 RAG 系统，集成多轮对话、混合检索、查询优化等企业级特性。

---

## 🎯 核心特性

### 🧠 智能语义分块

| 特性 | 说明 |
|------|------|
| **Max-Min 算法** | 基于句子语义相似度动态决定分块边界 |
| **两阶段分块** | 粗分 → 细分，平衡效率与精度 |
| **结构感知** | 识别 `[H1]-[H6]` 标题层级，不跨标题分块 |
| **滑动窗口重采样** | 处理长距离依赖，保证上下文连贯性 |

### 🔍 高级检索

| 特性 | 说明 |
|------|------|
| **混合检索** | BM25 关键词 + 向量语义，RRF 融合排序 |
| **Rerank 重排序** | 使用 `gte-rerank-v2` 精排 Top-N |
| **HNSW 索引调优** | 可配置 `M`/`efConstruction`/`ef` 参数 |
| **多查询检索** | 复杂问题分解为子查询，合并结果 |

### 💬 对话增强

| 特性 | 说明 |
|------|------|
| **多轮对话上下文** | 保留最近 N 轮对话，自动摘要历史 |
| **查询重写** | 解析代词指代（"它"、"这个文档"） |
| **上下文压缩** | 仅提取与问题相关的句子 |
| **答案引用标注** | `[1]` `[2]` 标注引用来源 |

### ⚡ 性能优化

| 特性 | 说明 |
|------|------|
| **Redis 语义缓存** | 相似查询命中缓存，减少 LLM 调用 |
| **流式响应 (SSE)** | 实时输出生成内容 |
| **优雅降级** | Redis/Milvus 不可用时自动回退 |

### 📄 文档支持

| 格式 | 扩展名 | 解析器 |
|------|--------|--------|
| PDF | `.pdf` | PyMuPDF |
| Word | `.docx`, `.doc` | python-docx |
| HTML | `.html`, `.htm` | BeautifulSoup (保留标题层级) |
| Markdown | `.md`, `.markdown` | Markdown → HTML (保留标题层级) |
| 纯文本 | `.txt`, `.text` | 原生读取 |

### 🖥️ 前端体验

| 特性 | 说明 |
|------|------|
| **PDF 原文预览** | 内嵌 PDF 查看器，支持缩放、翻页 |
| **Chunk 高亮定位** | 点击来源跳转到 PDF 对应位置 |
| **分块可视化** | 查看文档分块详情和相似度 |
| **流式回答** | 逐字显示生成结果 |

---

## 🏗️ 技术架构

```
┌─────────────────────────────────────────────────────────────┐
│                        Frontend (React)                      │
│   DocumentUpload │ ChatPanel │ PdfPreview │ ChunkViewer     │
└───────────────────────────┬─────────────────────────────────┘
                            │ HTTP/SSE
┌───────────────────────────┴─────────────────────────────────┐
│                     Backend (FastAPI)                        │
├─────────────────────────────────────────────────────────────┤
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌─────────────┐  │
│  │ Document │  │ Semantic │  │  Query   │  │    RAG      │  │
│  │  Parser  │→│ Chunker  │→│  Cache   │→│  Pipeline   │  │
│  └──────────┘  └──────────┘  └──────────┘  └─────────────┘  │
│                                                 │            │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐      │            │
│  │ Embedding│  │  Rerank  │  │   LLM    │←─────┘            │
│  │ (Qwen)   │  │ (GTE-v2) │  │(Qwen-turbo)                  │
│  └────┬─────┘  └────┬─────┘  └──────────┘                   │
└───────┼─────────────┼───────────────────────────────────────┘
        │             │
┌───────┴─────────────┴───────────────────────────────────────┐
│                   Storage Layer                              │
│  ┌─────────────────┐  ┌─────────────────┐                   │
│  │     Milvus      │  │      Redis      │                   │
│  │ (Vector + BM25) │  │ (Query Cache)   │                   │
│  └─────────────────┘  └─────────────────┘                   │
└─────────────────────────────────────────────────────────────┘
```

---

## 🚀 快速开始

### 前置要求

- Python 3.11+
- Node.js 18+
- Milvus 2.3+ (本地或 Zilliz Cloud)
- Redis 5.0+ (可选，用于查询缓存)
- 通义千问 API Key ([申请地址](https://dashscope.console.aliyun.com/))

### 1. 配置环境变量

在 `backend/` 目录下创建 `.env` 文件：

```bash
# ============ 必填配置 ============
# 通义千问 API Key
DASHSCOPE_API_KEY=your_dashscope_api_key

# Milvus 连接 (二选一)
# 方式1: Zilliz Cloud (推荐)
MILVUS_URI=https://your-cluster.zillizcloud.com
MILVUS_TOKEN=your_zilliz_token

# 方式2: 本地 Milvus
# MILVUS_HOST=localhost
# MILVUS_PORT=19530

# ============ 可选配置 ============
# Embedding 配置
EMBEDDING_PROVIDER=qwen                    # qwen | hash (测试用)
EMBEDDING_MODEL=text-embedding-v3
EMBEDDING_DIMENSION=1024
EMBEDDING_API_URL=                         # 自定义 DashScope API URL (留空使用默认)

# LLM 配置
LLM_MODEL=qwen-turbo                       # qwen-turbo | qwen-plus | qwen-max

# Rerank 配置
ENABLE_RERANK=true
RERANK_MODEL=gte-rerank-v2
RERANK_TOP_N=5

# 混合检索配置
ENABLE_HYBRID_SEARCH=true
HYBRID_BM25_WEIGHT=0.4
HYBRID_VECTOR_WEIGHT=0.6

# 向量索引配置 (HNSW)
VECTOR_INDEX_TYPE=HNSW                     # HNSW | IVF_FLAT | AUTOINDEX
HNSW_M=16                                  # 每节点最大连接数 (4-64)
HNSW_EF_CONSTRUCTION=200                   # 构建时搜索深度 (8-512)
HNSW_EF=64                                 # 查询时搜索深度 (1-32768)

# 多轮对话配置
CHAT_HISTORY_ROUNDS=5                      # 保留最近 N 轮完整对话
CHAT_ENABLE_SUMMARY=true                   # 自动摘要历史对话
CHAT_ENABLE_QUERY_REWRITE=true             # 查询重写 (解析指代)
CHAT_ENABLE_MULTI_QUERY=true               # 多查询检索
CHAT_MULTI_QUERY_MAX=3                     # 最大子查询数
CHAT_ENABLE_COMPRESSION=true               # 上下文压缩
CHAT_COMPRESSION_MAX_SENTENCES=5           # 每块最多保留句数

# 语义分块配置
MAX_CHUNK_SIZE=512
INIT_THRESHOLD=0.8
NEW_SENTENCE_THRESHOLD=0.85
ENABLE_TWO_PASS=true
ENABLE_HEADING_BOUNDARY=true

# Redis 查询缓存
ENABLE_QUERY_CACHE=true
REDIS_URL=redis://localhost:6379/0
CACHE_SIMILARITY_THRESHOLD=0.95            # 缓存命中相似度阈值
CACHE_TTL_SECONDS=3600                     # 缓存过期时间 (1小时)
CACHE_MAX_ENTRIES=1000                     # 最大缓存条目 (LRU 淘汰)
```

### 2. 启动后端

```bash
cd backend

# 创建虚拟环境
python -m venv venv

# 激活虚拟环境
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Windows CMD:
.\venv\Scripts\activate.bat
# Linux/macOS:
source venv/bin/activate

# 安装依赖
pip install -r requirements.txt

# 启动服务
uvicorn app.main:app --port 8000 --reload
```

### 3. 启动前端

```bash
cd frontend

# 安装依赖
npm install

# 启动开发服务器
npm run dev
```

### 4. 访问应用

| 服务 | 地址 |
|------|------|
| 前端界面 | http://localhost:5173 |
| API 文档 | http://localhost:8000/docs |
| ReDoc | http://localhost:8000/redoc |

---

## 📖 API 接口

### 文档管理

```bash
# 上传文档
POST /api/documents/upload
Content-Type: multipart/form-data
Body: file=@your_document.pdf

# 获取文档列表
GET /api/documents

# 获取文档分块详情
GET /api/documents/{doc_id}/chunks

# 获取文档原文件 (PDF 预览)
GET /api/documents/{doc_id}/file

# 删除文档
DELETE /api/documents/{doc_id}
```

### 检索与问答

```bash
# 语义检索
POST /api/search
{
  "query": "你的问题",
  "top_k": 5,
  "doc_ids": ["可选：指定文档ID"]
}

# RAG 问答 (同步)
POST /api/chat
{
  "question": "你的问题",
  "top_k": 5,
  "doc_ids": ["可选"],
  "history": [
    {"role": "user", "content": "之前的问题"},
    {"role": "assistant", "content": "之前的回答"}
  ],
  "history_summary": "可选：历史摘要"
}

# RAG 问答 (流式)
POST /api/chat/stream
{
  "question": "你的问题",
  "stream": true,
  "history": [...],
  "history_summary": "..."
}
# 返回 SSE 事件:
# data: {"token": "..."}           # 生成的文本片段
# data: {"sources": [...]}         # 检索到的来源
# data: {"history_summary": "..."}  # 更新的历史摘要
# data: [DONE]                      # 完成
```

### 缓存管理

```bash
# 获取缓存统计
GET /api/chat/cache/stats
# 返回: {"status": "connected", "entries": 42, "max_entries": 1000, ...}

# 清空缓存
DELETE /api/chat/cache
```

---

## 📁 项目结构

```
Milvus-Semantic-Chunking/
├── backend/
│   ├── app/
│   │   ├── main.py                    # FastAPI 入口
│   │   ├── config.py                  # 配置管理 (所有可配置项)
│   │   ├── api/routes/
│   │   │   ├── chat.py                # 问答接口 (含 SSE 流式)
│   │   │   ├── documents.py           # 文档管理接口
│   │   │   └── search.py              # 检索接口
│   │   ├── core/
│   │   │   ├── document_parser.py     # 多格式文档解析
│   │   │   ├── sentence_splitter.py   # 句子分割器
│   │   │   ├── semantic_chunker.py    # 语义分块算法
│   │   │   ├── embedding.py           # Embedding 接口
│   │   │   ├── reranker.py            # Rerank 重排序
│   │   │   ├── llm.py                 # LLM 接口 (含对话增强)
│   │   │   └── query_cache.py         # Redis 语义缓存
│   │   ├── db/
│   │   │   ├── milvus_client.py       # Milvus 连接管理
│   │   │   └── vector_store.py        # 向量存储 (混合检索)
│   │   └── models/
│   │       └── schemas.py             # Pydantic 模型
│   ├── uploads/                       # 上传文件存储
│   ├── requirements.txt
│   └── venv/                          # Python 虚拟环境
├── frontend/
│   ├── src/
│   │   ├── App.tsx                    # 主应用
│   │   ├── components/
│   │   │   ├── DocumentUpload.tsx     # 文档上传
│   │   │   ├── DocumentList.tsx       # 文档列表
│   │   │   ├── ChatPanel.tsx          # 对话面板
│   │   │   ├── ChunkViewer.tsx        # 分块查看器
│   │   │   └── PdfPreview.tsx         # PDF 预览器
│   │   └── services/
│   │       └── api.ts                 # API 调用
│   └── package.json
├── docs/
│   └── TUNING_GUIDE.md                # 调优指南
├── docker-compose.yml
└── README.md
```

---

## ⚙️ 配置详解

### 语义分块参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `MAX_CHUNK_SIZE` | 512 | 每块最大 token 数 |
| `INIT_THRESHOLD` | 0.8 | 初始相似度阈值 |
| `NEW_SENTENCE_THRESHOLD` | 0.85 | 新句子加入阈值 |
| `DRIFT_BAND` | 0.2 | Max-Min 漂移带 |
| `CHUNK_OVERLAP_RATIO` | 0.2 | 相邻块重叠比例 |

### 两阶段分块

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `ENABLE_TWO_PASS` | true | 启用两阶段分块 |
| `TWO_PASS_COARSE_THRESHOLD` | 0.65 | 粗分阈值 (宽松) |
| `TWO_PASS_REFINE_MIN_SENTENCES` | 5 | 细分最小句数 |
| `TWO_PASS_REFINE_THRESHOLD` | 0.9 | 细分阈值 (严格) |

### HNSW 索引调优

| 参数 | 默认值 | 范围 | 说明 |
|------|--------|------|------|
| `HNSW_M` | 16 | 4-64 | 每节点最大连接数，越大召回越好但内存更多 |
| `HNSW_EF_CONSTRUCTION` | 200 | 8-512 | 构建时搜索深度，越大索引质量越好 |
| `HNSW_EF` | 64 | 1-32768 | 查询时搜索深度，越大召回越好但更慢 |

> 📖 详细调优建议请参考 [调优指南](docs/TUNING_GUIDE.md)

---

## 🔄 RAG 流水线

```
用户问题
    │
    ▼
┌─────────────────┐
│  查询缓存检查   │ ◄── Redis 语义相似度匹配
└────────┬────────┘
         │ (未命中)
         ▼
┌─────────────────┐
│   查询重写      │ ◄── 解析代词指代 (基于对话历史)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  多查询分解     │ ◄── 复杂问题拆分为子查询
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   混合检索      │ ◄── BM25 + Vector + RRF
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Rerank 重排序  │ ◄── GTE-Rerank-v2
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   上下文压缩    │ ◄── 仅保留相关句子
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   LLM 生成      │ ◄── 带引用标注的回答
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   缓存结果      │ ◄── 存入 Redis
└────────┬────────┘
         │
         ▼
    流式返回答案 + 来源
```

---

## 🐳 Docker 部署

### 使用 Zilliz Cloud

```bash
# 只启动 Backend 和 Frontend，连接云端 Milvus
docker-compose up -d backend frontend

# 查看日志
docker-compose logs -f
```

### 使用本地 Milvus

```bash
# 启动完整服务栈（包含本地 Milvus 和 Redis）
docker-compose --profile local up -d

# 查看日志
docker-compose logs -f
```

---

## 📊 Schema 迁移

本项目为支持 **滑动窗口重采样** 等高级特性，会在向量库中新增字段。

由于 Milvus/Zilliz Cloud **不支持对既有 collection 原地加字段**，后端启动时会：

- 检测现有 collection 字段是否满足新 schema
- 如不满足，自动创建并使用 **`${MILVUS_COLLECTION_NAME}_v2`**
- 旧 collection 保留不动，可手动迁移或删除

---

## 🔧 常见问题

### Q: Redis 未启动会影响使用吗？

A: 不会。系统会优雅降级，跳过缓存直接执行查询。日志中会显示 `[QueryCache] Redis unavailable`。

### Q: 如何提高检索准确率？

A: 
1. 启用 Rerank (`ENABLE_RERANK=true`)
2. 调整混合检索权重 (`HYBRID_BM25_WEIGHT` / `HYBRID_VECTOR_WEIGHT`)
3. 启用多查询检索 (`CHAT_ENABLE_MULTI_QUERY=true`)

### Q: 中文分块效果不好？

A: 检查句子分割器是否正确识别中文句号。确保文档使用标准标点符号（。！？）。

### Q: PDF 高亮定位不准确？

A: PDF 文本层可能与视觉布局不完全一致（尤其是扫描版 PDF）。建议使用原生 PDF 文档。

---

## 📚 参考资料

- [先 Embedding 再 Chunking！RAG 分块新范式](https://mp.weixin.qq.com/s/eptXWW3yEUxgRewzCyfTeA)
- [Milvus 文档](https://milvus.io/docs)
- [通义千问 API](https://help.aliyun.com/zh/dashscope/)
- [PyMilvus Hybrid Search](https://milvus.io/docs/hybrid_search.md)

---

## 📄 License

MIT
