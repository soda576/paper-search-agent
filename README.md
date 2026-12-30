# 学术鸮 · ScholarOwl

在同一段对话里检索论文、比较方法、起草综述。点开表格或段落旁的页码，就能在右侧核对引用的原句。

**[下载 macOS 应用 · Apple Silicon](https://github.com/soda576/paper-search-agent/releases/download/v1.18/ScholarOwl-1.18-macOS-arm64.zip)**　·　[版本说明与校验文件](https://github.com/soda576/paper-search-agent/releases/tag/v1.18)　·　[系统架构](#系统架构)　·　[检索架构](#检索架构)　·　[从源码运行](#从源码运行)

![学术鸮研究对话，左侧对照论文方法，右侧高亮原文依据](docs/assets/1.18/09-source.png)

## 从一个问题开始

> 帮我找 5 篇长序列高效注意力的论文，按核心方法、评估任务和主要结果做一张对照表。再写一篇中文综述，标出每个结论的出处。

| 1 · 在首页提出问题 | 2 · 在结果上追加条件 |
| --- | --- |
| [![新对话和检索选项](docs/assets/1.18/01-home.png)](docs/assets/1.18/01-home.png) | [![按相关度展示的论文、年份和操作](docs/assets/1.18/04-search.png)](docs/assets/1.18/04-search.png) |

可以接着说「只看用过 Long Range Arena 的工作」。点「研究本轮」沿用检索结果，也可以从论文库选取已有文献。每个研究专题最多纳入 **50 篇**论文，实际参与分析的数量取决于全文和证据是否可用。

| 3 · 横向对比论文 | 4 · 从综述逐条核对证据 |
| --- | --- |
| [![对照表按论文列出核心方法、评估任务和主要结果](docs/assets/1.18/08-matrix.png)](docs/assets/1.18/08-matrix.png) | [![证据表把论点关联到具体论文、页码和引文](docs/assets/1.18/11-evidence.png)](docs/assets/1.18/11-evidence.png) |

需要改稿时，打开「LaTeX 写作」编辑副本，选中文字添加批注，或回看历史版本。对照表可导出 CSV，文稿和参考文献可导出 Markdown、LaTeX、BibTeX 等文件。PDF 预览还需要本地可用的排版资源。

| 5 · 从综述继续设计研究 | 6 · 编辑文稿与预览排版 |
| --- | --- |
| [![研究方案及可追溯的引用](docs/assets/1.18/proposal.png)](docs/assets/1.18/proposal.png) | [![左侧 LaTeX 源码与右侧 PDF 预览](docs/assets/1.18/writing.png)](docs/assets/1.18/writing.png) |

以上截图取自 1.18 桌面应用的不同实测任务。引用定位能帮助你找到原文，论断是否成立仍需结合上下文判断。

## 系统架构

![应用层、本地 API、任务状态、论文检索、全文研究、写作与存储的关系](docs/assets/1.18/architecture.png)

- [桌面入口](src/paper_search/desktop.py)通过 pywebview 打开应用。桌面端和浏览器共用 [React 界面](web/src) 与 [FastAPI 服务](src/paper_search/api.py)。
- [研究对话](src/paper_search/research/dialog.py)把提问拆成阅读、比较和撰写等任务。[任务服务](src/paper_search/research/jobs.py)记录进度、预算和取消状态。
- [研究仓库](src/paper_search/research/repository.py)将专题、文稿和证据关系保存在本机。点开引用时，通过[原文定位](src/paper_search/research/evidence.py)回查段落。

## 检索架构

![发现论文时并行查询和排序，进入研究后在全文中按页检索证据](docs/assets/1.18/retrieval.png)

**找论文。** [检索服务](src/paper_search/literature/search_service.py)结合题名、年份、期刊等限制，由[检索控制器](src/paper_search/orchestration/search_controller.py)按需选择来源。通过 DOI、arXiv ID、PMID 等标识[合并重复记录](src/paper_search/literature/candidate_pool.py)。深入检索可沿[引用关系](src/paper_search/citations/desktop.py)补查一跳，耗时随来源响应而变。

**找证据。** 进入专题后，系统尝试获取开放全文，也支持导入本地 PDF。[全文索引](src/paper_search/research/index.py)按页分段，以 SQLite FTS5 检索关键词，配置嵌入服务后可结合向量召回。没有可核对的全文时，可补充 PDF 或明确允许使用摘要。

## 安装和配置

下载 ZIP 后解压，将「学术鸮.app」移入「应用程序」。当前发布包适用于 Apple Silicon，采用本地临时签名，未经过 Apple 公证。macOS 可能提示无法验证开发者。可对照同一 Release 的 `SHA256SUMS.txt` 核对文件。

```bash
shasum -a 256 -c SHA256SUMS.txt
```

在左下角「设置」选择模型服务并填写自己的 API Key。可选 DeepSeek、Ollama 或自定义 OpenAI 兼容接口。使用 Serper 网页补查需要单独的密钥。源码环境可参考 [配置示例](.env.example)。

检索记录和论文库存放在本机。联网检索会向相应来源发送查询。调用云端模型时，问题和选用的论文片段会发送给所选服务商。请按文献的使用权限选择服务。

## 从源码运行

准备 Python 3.12 或 3.13、[uv](https://docs.astral.sh/uv/) 和 Node.js 22。首次启动时 CLI 会检查前端依赖并启动本地服务。

```bash
git clone https://github.com/soda576/paper-search-agent.git
cd paper-search-agent
uv sync --frozen --dev
uv run paper-search
```

在 macOS 上从源码运行桌面端：

```bash
(cd web && npm ci && npm run build)
uv run --extra desktop paper-search-desktop
```

### 开发验证

```bash
uv run pytest -q
uv run ruff check src tests
cd web
npm ci
npm test
npm run typecheck
npm run build
npx playwright install chromium
npm run test:e2e
```

仓库附带用于离线测试的小型合成 PDF。涉及本地论文、历史模型响应和专用排版环境的回放测试，在对应材料缺失时会跳过。浏览器测试使用隔离的测试服务，不能用来衡量在线检索速度或模型准确率。
