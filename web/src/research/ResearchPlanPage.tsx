import { useEffect, useState } from "react";

import {
  generatePlan,
  getResearchResult,
  getTopic,
  PLAN_TASK_STATE_LABEL,
  pollResearchJob,
  ResearchApiError,
  updatePlan,
  type PlanTask,
  type ResearchPaper,
  type TopicRead
} from "./api";

const researchTemplates = {
  methods: [
    ["方法提炼", "逐篇提炼输入、核心方法、数据集和评估方式，指出各方法解决了什么问题。",
      "method architecture input modality dataset evaluation 方法 输入 数据集 指标"],
    ["方法对比与复用", "比较选定论文的关键设计，说明哪些方法可以复用、适用条件及限制。区分论文结论和推断。",
      "architecture training comparison ablation generalization limitation 方法 对比 消融 局限"]
  ],
  review: [
    ["研究问题与文献脉络", "概述选定论文的研究问题，按主题归纳文献脉络。",
      "abstract introduction motivation challenge research problem method evidence 摘要 研究问题 研究背景"],
    ["方法与结果对照", "综合比较主要方法、数据集和结论。只有实验条件可比时才比较数值，注明对应设置。",
      "method dataset benchmark evaluation results conclusion 方法 数据集 指标 结果"],
    ["局限与研究空白", "归纳作者报告的局限、跨论文的证据冲突及尚未解决的问题。区分证据与推断。",
      "limitations future work discussion generalizability challenges 局限 未来工作 讨论"]
  ]
} as const;

/** 07 Research plan. The plan must be saved before a run can start. */
export function ResearchPlanPage({
  topic,
  papers,
  readyPaperIds,
  onTopicChange,
  capabilities,
  onOpenExecution
}: {
  topic: TopicRead;
  papers: ResearchPaper[];
  readyPaperIds: string[];
  onTopicChange: (topic: TopicRead) => void;
  capabilities: { chat_configured: boolean; unavailable_reasons: string[] } | null;
  onOpenExecution: () => void;
}) {
  const [goal, setGoal] = useState(topic.goal);
  const [tasks, setTasks] = useState<PlanTask[]>(topic.plan?.tasks ?? []);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [newQuestion, setNewQuestion] = useState("");

  useEffect(() => {
    setGoal(topic.goal);
    setTasks(topic.plan?.tasks ?? []);
  }, [topic.id, topic.goal, topic.plan]);

  async function regenerate() {
    if (busy) return;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const { job } = await generatePlan(topic.id, topic.plan_revision, goal);
      const finished = await pollResearchJob(job.id, () => undefined, () => undefined);
      if (!finished || finished.state !== "COMPLETED") {
        setError(
          capabilities?.chat_configured === false
            ? "未配置问答模型，无法自动生成研究计划。"
            : `计划生成未完成（${finished?.state ?? "未知"}）。`
        );
        return;
      }
      const result = await getResearchResult<{ tasks: PlanTask[]; revision: number }>(job.id);
      onTopicChange(await getTopic(topic.id));
      setTasks(result.result.tasks);
      setNotice("草案未保存");
    } catch (caught) {
      setError(caught instanceof ResearchApiError ? caught.message : "计划生成失败");
    } finally {
      setBusy(false);
    }
  }

  async function save() {
    if (busy) return;
    const selected = tasks.filter((task) => task.selected);
    if (!selected.length) {
      setError("至少保留一个研究任务。");
      return;
    }
    if (selected.length > 8) {
      setError("研究任务最多 8 个。");
      return;
    }
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const updated = await updatePlan(
        topic.id,
        topic.plan_revision,
        selected.map((task) => ({
          id: task.id,
          question: task.question,
          purpose: task.purpose,
          report_section: task.report_section,
          retrieval_hint: task.retrieval_hint,
          answer_requirements: task.answer_requirements,
          answer_constraints: task.answer_constraints,
          required_fields: task.required_fields,
          required_facts: task.required_facts,
          selected: true
        })),
        goal
      );
      onTopicChange(updated);
      setNotice(`计划已保存为版本 ${updated.plan_revision}。`);
    } catch (caught) {
      setError(
        caught instanceof ResearchApiError
          ? `${caught.message}（${caught.code}）`
          : "保存计划失败"
      );
    } finally {
      setBusy(false);
    }
  }

  function toggle(index: number) {
    setTasks((current) =>
      current.map((task, position) =>
        position === index ? { ...task, selected: !task.selected } : task
      )
    );
  }

  function remove(index: number) {
    setTasks((current) => current.filter((_, position) => position !== index));
  }

  function addTask() {
    const question = newQuestion.trim();
    if (!question) return;
    if (tasks.length >= 8) {
      setError("研究任务最多 8 个。");
      return;
    }
    setTasks((current) => [
      ...current,
      {
        id: crypto.randomUUID(),
        question,
        purpose: "",
        selected: true,
        state: "PENDING"
      }
    ]);
    setNewQuestion("");
  }

  function addTemplate(kind: keyof typeof researchTemplates) {
    const template = researchTemplates[kind];
    const existingSections = new Set(tasks.map((task) => task.report_section));
    const newSections = template.filter(([section]) => !existingSections.has(section));
    if (tasks.length + newSections.length > 8) {
      setError("研究任务最多 8 个，请先移除不需要的任务。");
      return;
    }
    setTasks([...tasks, ...newSections.map(([section, question, hint]): PlanTask => ({
      id: crypto.randomUUID(), question, purpose: "", report_section: section, retrieval_hint: hint,
      selected: true, state: "PENDING",
      answer_constraints: [
        "结论引用已选论文全文中的具体页码。仅能确认部分论文时，明确列出证据不足的论文。",
        "每篇论文的作者结论与跨论文推断分开表述。"
      ]
    }))]);
    setError("");
    setNotice(newSections.length ? "已添加模板任务，保存后可执行。" : "当前计划已包含这些任务。");
  }

  const hasUnsavedChanges = goal !== topic.goal || JSON.stringify(tasks) !== JSON.stringify(topic.plan?.tasks ?? []);

  return (
    <div className="split research-result-layout">
      <section className="split-main pane-main">
        <div className="section-head">
          <div>
            <h2>确认研究计划</h2>
            <p className="section-dek">
              计划版本 {topic.plan_revision}
              {topic.plan ? ` · 共 ${topic.plan.tasks.length} 项` : " · 尚未保存"}
            </p>
          </div>
          <button className="btn ghost" type="button" onClick={regenerate} disabled={busy}>
            {busy ? "生成中…" : "生成计划草案"}
          </button>
        </div>

        <div className="action-row" aria-label="研究模板">
          <button className="btn ghost small" type="button" disabled={busy || !papers.length}
            onClick={() => addTemplate("methods")}>方法提炼</button>
          <button className="btn ghost small" type="button" disabled={busy || !papers.length}
            onClick={() => addTemplate("review")}>文献综述</button>
        </div>

        <div className="field">
          <label htmlFor="plan-goal">研究目标</label>
          <textarea
            id="plan-goal"
            value={goal}
            onChange={(event) => setGoal(event.target.value)}
          />
        </div>

        {capabilities && !capabilities.chat_configured ? (
          <div className="notice" role="status">
            <strong>自动生成计划当前不可用。</strong>
            <ul style={{ margin: "6px 0 0", paddingLeft: "18px" }}>
              {capabilities.unavailable_reasons.map((reason) => (
                <li key={reason}>{reason}</li>
              ))}
            </ul>
          </div>
        ) : null}

        <h3 className="pane-title">研究任务</h3>
        {tasks.length ? (
          <div className="plan-list">
            {tasks.map((task, index) => (
              <div className="plan-row" key={task.id}>
                <input
                  type="checkbox"
                  checked={task.selected}
                  aria-label={`选择研究任务 ${index + 1}`}
                  onChange={() => toggle(index)}
                />
                <span className="ordinal">{index + 1}</span>
                <div className="plan-text">
                  {task.report_section ? <strong>{task.report_section}</strong> : null}
                  <div className="plan-question">{task.question}</div>
                  {task.purpose ? <div className="plan-purpose">{task.purpose}</div> : null}
                  {task.answer_requirements?.length ? <ul className="plan-purpose">
                    {task.answer_requirements.map((requirement) => <li key={requirement.id}>{requirement.description}</li>)}
                  </ul> : null}
                  {task.answer_constraints?.length ? <div className="plan-purpose">回答约束：{task.answer_constraints.join("；")}</div> : null}
                </div>
                <span className="status">{PLAN_TASK_STATE_LABEL[task.state]}</span>
                <button
                  className="text-button danger"
                  type="button"
                  onClick={() => remove(index)}
                  aria-label={`删除研究任务 ${index + 1}`}
                >
                  删除
                </button>
              </div>
            ))}
          </div>
        ) : null}

        <div className="plan-add">
          <div className="field">
            <label htmlFor="plan-new">添加子问题</label>
            <input
              id="plan-new"
              type="text"
              value={newQuestion}
              onChange={(event) => setNewQuestion(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter") {
                  event.preventDefault();
                  addTask();
                }
              }}
            />
          </div>
          <button className="btn ghost small" type="button" onClick={addTask} disabled={!newQuestion.trim()}>
            添加
          </button>
        </div>

        {error ? (
          <div className="notice error" role="alert">
            {error}
          </div>
        ) : null}
        {notice ? <div className="notice info">{notice}</div> : null}

        <div className="action-row">
          <button className="btn accent" type="button" onClick={save} disabled={busy || !tasks.length}>
            保存计划
          </button>
          {topic.plan ? <button className="btn ghost" type="button" disabled={busy || hasUnsavedChanges}
            onClick={onOpenExecution}>前往执行</button> : null}
        </div>
      </section>

      <aside className="split-side pane-side">
        <h2 className="pane-title">选中论文（{papers.length}）</h2>
        <ul className="material-list">
          {papers.map((paper) => (
            <li key={paper.id} className="material-item">
              <span>{paper.candidate.title}</span>
              {readyPaperIds.includes(paper.id) ? <span className="status ready">全文就绪</span>
                : <span className="status pending">缺少全文</span>}
            </li>
          ))}
        </ul>
      </aside>
    </div>
  );
}
