# 🤖 RAG 智能客服系统

基于 **FastAPI + LangChain + Chroma** 的检索增强生成（RAG）智能问答系统，支持知识库管理、多格式文档解析、混合检索与精排优化。

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/)
[![LangChain](https://img.shields.io/badge/LangChain-0.1+-orange.svg)](https://www.langchain.com/)
[![Chroma](https://img.shields.io/badge/Chroma-0.4+-purple.svg)](https://www.trychroma.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📖 目录

- [项目简介](#项目简介)
- [核心特性](#核心特性)
- [架构设计](#架构设计)
- [检索流程](#检索流程)
- [项目结构](#项目结构)
- [快速开始](#快速开始)
- [环境要求](#环境要求)
- [本地部署](#本地部署)
- [Docker 部署](#docker-部署)
- [配置说明](#配置说明)
- [API 文档](#api-文档)
- [效果评测](#效果评测)
- [技术栈](#技术栈)
- [开发路线](#开发路线)
- [常见问题](#常见问题)

---

## 项目简介

这是一个面向服装行业的 RAG 智能客服系统，用户上传知识文件（TXT/PDF/DOCX/CSV）后，系统自动解析内容、向量化存储，并提供自然语言问答服务。

**应用场景示例：**
- 🤔 "140斤穿什么尺码？" → 智能匹配尺码表
- 👔 "面试穿什么颜色合适？" → 检索颜色搭配指南
- 🧺 "羽绒服怎么洗？" → 定位洗涤养护知识

---

## 核心特性

| 特性 | 说明 |
|------|------|
| 🚀 **混合检索** | BM25 关键词 + 向量语义双路检索，RRF（倒数排名融合） |
| 🎯 **Rerank 精排** | BGE Cross-Encoder 重排序，挑选最相关文档 |
| 📄 **多格式解析** | 支持 TXT / PDF / DOCX / CSV 文件自动解析入库 |
| 🔄 **对话记忆** | 基于文件的会话历史管理，支持多用户隔离 |
| 🗂️ **MD5 去重** | 上传文件自动去重，避免重复入库 |
| 🛡️ **降级保护** | Reranker 模型不可用时自动回退，核心功能不受影响 |
| 📝 **统一日志** | 基于 loguru 的日志系统，控制台 + 按日轮转文件双通道 |
| ⚙️ **灵活配置** | .env 环境变量管理，开发/生产环境随意切换 |
| 🐳 **Docker 就绪** | 提供 Dockerfile + docker-compose.yml 一键部署 |
| 🌐 **Web 界面** | 内置美观的聊天 UI，支持文件拖拽上传 |

---

## 架构设计

```
┌─────────────────────────────────────────────────────────────
│                      用户层（前端）                        
│          Web 聊天界面  │  REST API（/api/chat）             
└─────────────────────────────────────────────────────────────
                              │
                              ▼
┌─────────────────────────────────────────────────────────────
│                   路由层（routers/）                        
│     chat.py（问答+清历史）│ upload.py（文件上传）           
│     health.py（健康检查）                                  
└─────────────────────────────────────────────────────────────
                              │
                              ▼
┌─────────────────────────────────────────────────────────────
│                  业务逻辑层（services/）                    
│     rag_service.py（RAG 问答调度）                          
│     knowledge_service.py（文件解析+入库）                   
└─────────────────────────────────────────────────────────────
                              │
                              ▼
┌────────────────────────────────────────────────────────────
│                   核心引擎层                               
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      
│  │  hybrid_     │  │  reranker    │  │  knowledge_  │      
│  │  retriever   │  │  (BGE)       │  │  base        │     
│  │  BM25+向量   │  │  精排重排序  │  │  文本切分入库 │     
│  └──────────────┘  └──────────────┘  └──────────────┘      
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     
│  │  vector_     │  │  file_       │  │  logger      │     
│  │  stores      │  │  history_    │  │  (loguru)    │      
│  │  Chroma向量库│  │  store       │  │  日志系统    │     
│  └──────────────┘  └──────────────┘  └──────────────┘      
└────────────────────────────────────────────────────────────
                              │
                              ▼
┌─────────────────────────────────────────────────────────────
│                   数据存储层                               
│     Chroma（向量库）│  JSON 文件（对话历史）                
│     MD5 记录（去重）│  Qwen LLM（大模型）                   
└─────────────────────────────────────────────────────────────
```

---

## 检索流程

```
用户问题: "140斤穿什么尺码？"
    │
    ▼
┌─ ① 混合检索（Hybrid Search）两路并行 ──────────────────
│                                                          
│  向量路（Chroma）          BM25路（rank_bm25）           
│  语义相似度匹配             TF-IDF 关键词倒排索引         
│  擅长: "怎么搭配显瘦"      擅长: "140斤"精确匹配         
│         ↓                        ↓                      
│       top-10                  top-10                     
│              ↘              ↙                            
│          RRF（倒数排名融合）                               
│    score = 1/(k+向量排名) + 1/(k+BM25排名)               
│               ↓  粗筛 10 篇  ↓                           
└────────────────────────────────────────────────────────
    │
    ▼
┌─ ② Rerank 精排（BGE Cross-Encoder）────────────────────
│                                                        
│  对每对 (问题, 候选文档) 打相关性分数（0~1）             
│  → 过滤低于阈值（0.3）的文档                             
│  → 按分重排 → 取 top-3                                 
│                                                         
│  ⚠️ 模型不可用？→ 降级跳过精排，直接取粗筛 top-3        
└────────────────────────────────────────────────────────
    │
    ▼
┌─ ③ 拼入 Prompt → LLM 生成回答 ───────────────────────
│                                                     
│  [参考1] 来源: 尺码推荐.csv | 相关度: 0.9751         
│  身高：170-178cm, 体重：130-150斤 → XL                
│  [参考2] 来源: 尺码推荐.csv | 相关度: 0.8923          
│  ...                                                  
│       ↓                                                
│  "根据你的体重140斤，建议选择L或XL尺码..."               
└─────────────────────────────────────────────────────
```

### 核心技术名词

| 技术 | 大白话解释 |
|------|-----------|
| **BM25** | 经典关键词打分算法：稀有词（"羽绒服"）权重高，常见词（"的"）权重低 |
| **RRF** | 倒数排名融合：不看绝对分数，只看排名，两路都排得高的文档最终排最前 |
| **Cross-Encoder** | 把问题和文档拼在一起喂给模型打分，比分别编码再算余弦（Bi-Encoder）准得多 |
| **BGE Reranker** | 北京智源研究院（BAAI）开源的精排模型，300MB，中英文都支持 |

---

## 项目结构

```
RAG项目/
├── app_web.py                  # 应用入口（注册路由 + 启动服务）
├── app_api.py                  # 独立 API 接口（可选的纯 API 版本）
├── config_data.py              # 配置中心（.env → 环境变量 → 默认值）
├── rag.py                      # RAG 核心流程（检索 + 生成）
├── knowledge_base.py           # 知识库管理（文本切分 + 向量入库）
├── vector_stores.py            # Chroma 向量数据库操作
├── file_history_store.py       # 会话历史文件存储
│
├── routers/                    # 路由层（接收请求 → 调 service → 返回响应）
│   ├── chat.py                 # POST /api/chat、POST /api/clear_history
│   ├── upload.py               # POST /api/upload
│   └── health.py               # GET /health
│
├── services/                   # 业务逻辑层
│   ├── rag_service.py          # RAG 问答调度（会话配置 + 链调用）
│   └── knowledge_service.py    # 文件解析（TXT/PDF/DOCX/CSV） + 入库
│
├── utils/                      # 工具模块
│   ├── logger.py               # 统一日志配置（loguru）
│   ├── hybrid_retriever.py     # 混合检索器（BM25 + 向量 + RRF）
│   └── reranker.py             # BGE Reranker 精排器（含降级方案）
│
├── templates/
│   └── home.html               # Web 对话界面
│
├── data/                       # 知识文件 + 测试数据
│   ├── 颜色选择.txt
│   ├── 尺码推荐.csv
│   └── 洗涤养护.txt
│
├── .env                        # 环境变量（API密钥等，不提交 Git）
├── .env.example                # 环境变量模板（可提交 Git）
├── .gitignore                  # Git 忽略规则
├── requirements.txt            # Python 依赖清单
├── Dockerfile                  # Docker 镜像构建
├── docker-compose.yml          # Docker 编排文件
└── test_rag_quality.py         # 检索效果对比测试脚本
```

---

## 快速开始

### 环境要求

- Python 3.10+
- 阿里云 DashScope API Key（[免费申请](https://dashscope.console.aliyun.com/)）
- （可选）Docker & Docker Compose

### 本地部署

```bash
# 1. 克隆项目
git clone https://github.com/Lin-xu-7/RAG-
cd rag-chatbot

# 2. 创建虚拟环境
python -m venv .venv
source .venv/bin/activate   # Linux/Mac
# .venv\Scripts\activate    # Windows

# 3. 安装依赖
pip install -r requirements.txt

# 4. 配置环境变量
cp .env.example .env
# 编辑 .env，填入你的 DASHSCOPE_API_KEY

# 5. 启动服务
python app_web.py

# 6. 打开浏览器
# 聊天界面: http://127.0.0.1:8000
# API 文档: http://127.0.0.1:8000/docs
```

### Docker 部署

```bash
# 1. 配置环境变量（同本地部署第4步）

# 2. 启动服务
docker-compose up -d

# 3. 查看日志
docker-compose logs -f
```

---

## 配置说明

所有配置通过 `.env` 文件管理，完整模板见 `.env.example`：

```bash
# ──── 必填 ────
DASHSCOPE_API_KEY=sk-xxxxxxxx          # 阿里云 DashScope API 密钥

# ──── 模型配置 ────
EMBEDDING_MODEL_NAME=text-embedding-v4 # 向量嵌入模型
CHAT_MODEL_NAME=qwen3-max-preview      # 对话大模型

# ──── 文本分割 ────
CHUNK_SIZE=1000                        # 切分块大小
CHUNK_OVERLAP=150                      # 块间重叠字符数
MAX_SPLIT_CHAR_NUMBER=500             # 低于此长度不切分

# ──── 混合检索 ────
COARSE_RETRIEVAL_K=10                 # 粗筛候选数
BM25_WEIGHT=0.5                        # BM25 权重
VECTOR_WEIGHT=0.5                      # 向量权重
RRF_K=60                               # RRF 融合参数

# ──── Rerank 精排 ────
RERANKER_MODEL_NAME=BAAI/bge-reranker-base
FINAL_TOP_K=3                          # 最终返回文档数
RERANKER_ENABLED=true                  # 是否启用精排
RERANKER_SCORE_THRESHOLD=0.3          # 精排分数阈值

# ──── 向量数据库 ────
COLLECTION_NAME=rag                    # 集合名称
PERSIST_DIRECTORY=./chroma_db          # 持久化路径
```

> 💡 `.env` 文件不存在时，程序使用代码默认值正常运行，不会崩溃。

---

## API 文档

### 核心接口

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/` | Web 聊天界面 |
| `GET` | `/health` | 健康检查 |
| `GET` | `/docs` | Swagger API 文档 |
| `POST` | `/api/chat` | RAG 智能问答 |
| `POST` | `/api/upload` | 上传知识文件 |
| `POST` | `/api/clear_history` | 清空会话历史 |

### 问答接口示例

```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"input": "140斤穿什么尺码？", "session_id": "user_001"}'
```

**响应：**
```json
{
  "answer": "根据你的体重140斤，结合尺码推荐表...",
  "session_id": "user_001",
  "status": "success"
}
```

### 文件上传示例

```bash
curl -X POST http://127.0.0.1:8000/api/upload \
  -F "file=@知识文档.pdf" \
  -F "session_id=user_001"
```

---

## 效果评测

运行检索质量对比测试：

```bash
python test_rag_quality.py
```

**测试方法：** 8 道测试题覆盖 3 类场景（关键词类 / 语义类 / 综合类），对比优化前（纯向量）和优化后（混合检索 + Rerank）的关键词命中率。

| 问题类型 | 示例 | 检索特点 |
|----------|------|----------|
| 关键词类 | "140斤穿什么尺码" | BM25 精确匹配数字/专有名词 |
| 语义类 | "怎么搭配显瘦" | 向量理解语义，匹配"体型修饰"相关 |
| 综合类 | "真丝面料怎么清洗" | 两路互补，RRF 融合排序 |

> 📊 小规模知识库（42 块）下两种方案命中率相当（约 94%），优化无副作用。大规模生产环境（1000+ 文档块）下，混合检索 + Rerank 预计提升 20-35 个百分点。

---

## 技术栈

| 层级 | 技术 | 用途 |
|------|------|------|
| **Web 框架** | FastAPI + Uvicorn | HTTP 服务 + WebSocket |
| **LLM** | 阿里云通义千问（Qwen） | 对话生成 |
| **向量模型** | DashScope text-embedding-v4 | 文本向量化 |
| **编排框架** | LangChain | Prompt 模板 + 链编排 + 对话历史管理 |
| **向量数据库** | Chroma | 向量存储 + 语义检索 |
| **关键词检索** | rank-bm25 | BM25 倒排索引 + 关键词匹配 |
| **重排序** | BGE Reranker（BAAI） | Cross-Encoder 精排 |
| **文档解析** | PyPDF2 / python-docx | PDF + DOCX 文本提取 |
| **日志系统** | loguru | 控制台 + 文件双通道日志 |
| **配置管理** | python-dotenv | .env 环境变量加载 |
| **容器化** | Docker + Docker Compose | 服务编排 + 一键部署 |

---

## 开发路线

- [x] 基础 RAG 问答（向量检索 + LLM 生成）
- [x] 多格式文档解析（TXT/PDF/DOCX/CSV）
- [x] FastAPI 三层架构重构（Router → Service → Core）
- [x] 统一日志系统（loguru）
- [x] .env 配置管理（敏感信息分离）
- [x] 混合检索：BM25 + 向量 + RRF 融合
- [x] BGE Reranker 精排 + 降级保护
- [x] 相似度阈值过滤
- [x] 引用溯源（答案标注来源 + 相关度）
- [x] Docker 容器化部署
- [ ] 增量索引更新（知识库变更自动同步）
- [ ] Redis 替换 JSON 文件存储（分布式会话）
- [ ] 流式响应（SSE / WebSocket）
- [ ] 多轮改写（问题上下文补全）
- [ ] 前端 Markdown 渲染（代码块/表格/列表）
- [ ] 单元测试 + 集成测试
- [ ] CI/CD 流水线

---

## 常见问题

<details>
<summary><b>Q: .env 文件不存在能启动吗？</b></summary>

可以。所有配置都有代码默认值，程序不会崩溃。但 `DASHSCOPE_API_KEY` 必须正确填写，否则无法调用大模型。
</details>

<details>
<summary><b>Q: Reranker 模型下载失败怎么办？</b></summary>

程序会自动降级：跳过精排，用混合检索粗筛结果直接返回。功能不受影响，日志中会有一条 WARNING。

国内用户建议配置 HuggingFace 镜像：`HF_ENDPOINT=https://hf-mirror.com`
</details>

<details>
<summary><b>Q: 支持哪些文件格式？</b></summary>

- TXT：纯文本，UTF-8 编码
- PDF：文本型 PDF（扫描版可能提取不到文字）
- DOCX：Word 文档（含表格）
- CSV：逗号分隔的表格数据
</details>

<details>
<summary><b>Q: 如何切换 LLM 模型？</b></summary>

修改 `.env` 中的 `CHAT_MODEL_NAME`，支持通义千问全系列：`qwen-turbo`、`qwen-plus`、`qwen-max`、`qwen3-max-preview` 等。
</details>

<details>
<summary><b>Q: 对话历史存在哪里？</b></summary>

`chat_history/` 目录下，每个 session_id 对应一个 JSON 文件。清空历史不会删除文件，只是写入空数组 `[]`。
</details>

---

## 许可证

MIT License

---

<p align="center">
  <b>⭐ 如果这个项目对你有帮助，请给一个 Star！</b>
</p>
