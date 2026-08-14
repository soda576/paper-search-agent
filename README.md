# 智能论文搜索推荐系统

一个面向真实科研问题的 training-free 论文检索工作台。输入自然语言研究问题后，系统会解析时间、主题和论文类型约束，动态检索多个学术元数据源，执行一次查询演化与一跳引用扩展，再通过 DeepSeek Flash 做集合级排序，给出可追溯的 Top-10 结果。

项目同时提供本地知识库、中文摘要缓存、检索历史和真实 Agent 阶段进度。它只处理标题、摘要与公开元数据，不下载 PDF，不建设全文或向量索引。

## 界面预览

### 安静、聚焦的论文检索首页

![智能论文搜索推荐系统首页](docs/assets/screenshots/home.png)

| 可解释的检索结果与摘要 | SQLite 本地知识库 |
|---|---|
| ![论文检索结果、摘要证据与入库操作](docs/assets/screenshots/search-results.png) | ![支持文件夹与筛选的本地论文知识库](docs/assets/screenshots/knowledge-library.png) |

### 本地安全配置

![API Key 本地设置面板](docs/assets/screenshots/settings.png)

截图来自真实本地运行版本；检索结果由已保存历史恢复，没有为截图重新调用论文源或模型。设置页只显示配置状态，不显示已保存凭证明文。

## 你可以用它做什么

- 用中文或英文描述研究问题，不必手写复杂检索式；
- 查看 Query Router、Query Evolver、Academic Search、Citation Explorer、Flash Ranker 的真实执行状态；
- 获取固定语义的 Top-10 正式结果，并展开更多相关候选；
- 自动总结 Top-5，按需总结其余论文；总结严格基于后端已保存摘要，缺摘要不调用模型；
- 一键收藏论文到 SQLite 本地知识库，创建文件夹、移动、筛选和移除论文；
- 从最近检索恢复结果，命中摘要缓存时不重复消耗模型调用。

## 最快启动：一个命令打开 CLI + WebUI

### 环境要求

- Python 3.12；
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/)；
- Node.js 20 或更高版本（自带 npm）。

首次克隆后执行：

```bash
uv sync --frozen
uv run paper-search
```

`paper-search` 会自动完成以下工作：

1. 首次启动时安装 WebUI 依赖；
2. 同时启动 FastAPI 与 React/Vite；
3. 默认打开浏览器；
4. 端口冲突时自动寻找相邻空闲端口；
5. 从网页保存设置后自动重载 API；
6. 按 `Ctrl+C` 同时停止它启动的两个服务。

常用选项：

```bash
# 不自动打开浏览器
uv run paper-search --no-browser

# 指定首选端口（被占用时仍会自动顺延）
uv run paper-search --api-port 8001 --web-port 5173

# 等价的模块启动方式
uv run python -m paper_search
```

默认地址为 `http://127.0.0.1:5173/`，API 为 `http://127.0.0.1:8001/`；终端会打印本次实际采用的地址。

## 在 WebUI 配置 API Key

打开页面右上角的齿轮按钮，可以一次填写所有运行配置。保存后的凭证位于：

```text
data/runtime.env
```

该文件被 Git 忽略，并在 macOS/Linux 上写为仅当前用户可读写的 `0600` 权限。设置 API 只返回“是否已配置”，不会把 Key 明文传回前端；Key 也不会写入 SQLite、检索结果或日志。

如果使用统一的 `paper-search` 命令，保存后 API 会自动重载。若你单独运行 Uvicorn，则需要手动重启后端才能应用新配置。

### 到底需要哪些 Key

| 配置 | 必要性 | 用途 | 获取方式 |
|---|---|---|---|
| DeepSeek API Key | **完整链路必需** | Router、Evolver、Flash Ranker、中文摘要 | 登录 [DeepSeek 开放平台](https://platform.deepseek.com/api_keys)，创建并复制 API Key；官方 Base URL 为 `https://api.deepseek.com` |
| OpenAlex API Key | **推荐** | 论文与引用元数据召回 | 登录 [OpenAlex API 设置](https://openalex.org/settings/api) 创建免费 Key；OpenAlex 自 2026-02-13 起要求 API 请求携带 Key |
| Semantic Scholar API Key | 推荐 | 论文检索与一跳 references 引用扩展 | 在 [Semantic Scholar Academic Graph API](https://www.semanticscholar.org/product/api) 点击 “Request an API Key”，Key 会通过邮件发放 |
| NCBI API Key | 可选 | 提高 PubMed E-utilities 限速 | 注册/登录 [NCBI Account](https://account.ncbi.nlm.nih.gov/)，进入 Account Settings → API Key Management → Create an API Key；建议同时填写联系邮箱 |
| Serper API Key | 可选 | 增加 Google Scholar/网页搜索补充召回 | 在 [Serper](https://serper.dev/) 注册后进入 Dashboard 获取 Key；官方提供有限免费查询额度，后续可能计费 |

Crossref 与 arXiv 在本项目当前用法下不需要 API Key。

只填写 DeepSeek API Key 时，系统会自动采用：

```text
SELECTOR_BASE_URL=https://api.deepseek.com
SELECTOR_MODEL=deepseek-v4-flash
```

如果使用其他 OpenAI-compatible 服务，可以在设置中覆盖 Base URL 与模型名。模型调用可能产生费用，项目只记录供应商返回的 Token 使用量，不自行估算账单金额；最终费用以供应商控制台为准。

## 使用流程

1. 启动项目，点击右上角齿轮完成 Key 配置；
2. 在“论文检索”输入研究问题，建议包含主题、方法、年份或数据集等约束；
3. 点击“开始检索”，展开“检索过程”查看真实阶段状态；
4. 浏览 Top-10，查看摘要证据、来源链接与匹配原因；
5. 第 6–10 篇及更多候选可按需生成摘要；
6. 点击“加入知识库”，再到顶部“知识库”进行文件夹管理和筛选；
7. 使用“最近检索”恢复已经保存的结果，不重新发起外部搜索。

数据默认持久化到 `data/searches.sqlite3`。其中只保存论文元数据、检索记录、知识库关系和摘要缓存；删除 `data/` 会丢失本地数据，请按需备份。

## 算法架构

```mermaid
flowchart LR
    Q["自然语言研究问题"] --> R["Query Router<br/>约束解析与来源路由"]
    R --> S["Academic Search<br/>Crossref · OpenAlex · S2 · arXiv · PubMed"]
    R --> E["Query Evolver<br/>一次有界查询演化"]
    E --> S
    S --> C["Citation Explorer<br/>3 个种子 · references-only · 一跳"]
    C --> M["候选池<br/>稳定 ID 去重 · 元数据融合"]
    S --> M
    M --> P["Pre-rank Top-100"]
    P --> F["DeepSeek Flash<br/>Set-level Ranker Top-20"]
    F --> O["P23 固定输出<br/>Top-10 + additional_items"]
    O --> A["摘要服务<br/>仅基于已保存摘要 · SQLite 缓存"]
    O --> K["本地知识库<br/>文件夹 · 筛选 · 持久化"]
```

运行时展示的阶段来自后端任务状态：只有实际开始或完成对应处理后才会更新，不使用前端计时器伪造成功，也不展示模型隐藏思维链。

### 固定算法边界

- 不微调模型；
- 不下载 PDF，不建设全文或 Dense 全量论文索引；
- 不把 gold、scorer 或 test 结果送入运行时或 Prompt；
- P23 在 `competition_mode` 下固定输出前 10 篇，`additional_items` 不参与正式评分；
- Ranker/模型协议失败时记录失败码并确定性回退，不伪造模型结果；
- 摘要输入只能来自后端已保存候选，前端不能上传任意摘要作为模型输入。

更完整的算法设计、实验数据与限制见 [Training-Free 最终方案与实验报告](docs/2026-08-10-training-free-final-architecture-and-results.md)，排版版见 [Word 报告](docs/智能论文搜索系统-Training-Free最终方案与实验报告.docx)。

## 当前效果与工程能力

| 模块 | 当前表现 |
|---|---|
| 检索体验 | 自然语言输入、真实阶段追踪、完成后自动折叠、Top-10 与更多候选分层展示 |
| 结果解释 | 来源证据、匹配原因、摘要原文折叠、严格基于摘要的 1–2 句中文总结 |
| 本地知识库 | 默认未分类、自定义文件夹、重命名/删除、论文移动/移除、筛选、刷新后持久化 |
| 可恢复性 | 最近 8 次检索、保存结果恢复、摘要指纹缓存、Provider 失败降级 |
| 可部署性 | 单命令 CLI + WebUI、Docker Compose、GitHub Actions、桌面/手机 E2E |
| 安全边界 | Key 独立本地文件、状态接口脱敏、日志脱敏、`.env`/`data` 默认不入 Git |

最终实验摘要（不是主办方隐藏测试成绩）：

| 数据集 | 状态 | Macro Precision | Macro Recall | Comparable Macro F1 |
|---|---|---:|---:|---:|
| AutoScholarQuery dev100 | 97/100 eligible，开发诊断 | 0.201031 | 0.182709 | 0.191432 |
| AutoScholarQuery test1000 | 927/1000 eligible，不完整诊断 | 0.169382 | 0.171591 | 0.170479 |
| RealScholarQuery test50 | 50/50 complete，历史暴露 | 0.356667 | 0.061736 | 0.105253 |

Auto test 有 73 条已分类失败，不能表述为完整正式分数；Real test 已被历史版本使用，不能表述为盲测。该项目适合作为可复现的 training-free 检索基线与全栈工程项目，不应据此宣称达到领先方法水平。

## Docker Compose

```bash
cp .env.example .env
# 在本机 .env 中填写需要的配置
docker compose up --build
```

打开 `http://127.0.0.1:5173/`。知识库和缓存保存在命名卷 `paper_search_data` 中。停止服务：

```bash
docker compose down
```

如仍需数据，不要添加 `--volumes`。Docker 模式暂不监视网页配置文件，修改 `.env` 后需要重启容器。

## 手动开发方式

统一命令之外，也可以分别启动：

```bash
# 终端 1
uv run uvicorn paper_search.api:app --host 127.0.0.1 --port 8001

# 终端 2
cd web
npm ci
npm run dev
```

也支持旧的环境变量和 `PAPER_SEARCH_KEY_FILE=/absolute/path/to/api-key.txt`。环境变量优先于密钥文件；完整变量示例见 [.env.example](.env.example)。

## API 入口

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/health` | 健康检查 |
| `GET/PUT` | `/api/v1/settings` | 获取脱敏配置状态 / 一次保存本地配置 |
| `POST` | `/api/v1/search-jobs` | 创建异步检索任务 |
| `GET` | `/api/v1/search-jobs/{id}` | 获取真实阶段进度 |
| `POST` | `/api/v1/searches` | 兼容旧同步检索 API |
| `GET` | `/api/v1/searches/{id}/results` | 读取正式结果与更多候选 |
| `GET/POST` | `/api/v1/searches/{id}/summaries` | 读取摘要缓存 / 生成指定候选摘要 |
| `GET/POST/PATCH/DELETE` | `/api/v1/library/...` | 知识库与文件夹管理 |

## 开发者验证

```bash
uv run pytest -q
uv run ruff check src tests
git diff --check

cd web
npm test
npm run typecheck
npm run build
npm run test:e2e
```

GitHub Actions 会执行后端、前端和 Chromium E2E 检查。E2E 使用隔离 fixture SQLite，不调用真实论文来源或模型。冻结评测运行方式见 [Frozen PaSa Test Runbook](docs/2026-08-05-frozen-pasa-test-runbook.md)；不要把公开 Auto/Real test 重新当作开发集调参。
