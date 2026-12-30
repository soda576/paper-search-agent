import { MAX_TOPIC_PAPERS } from "./studyIntent";
import { useCallback, useEffect, useState } from "react";
import { FileText, Folders } from "lucide-react";
import type { LibraryTopicSelection } from "../KnowledgeLibraryPage";

import {
  getTopic,
  JOB_STATE_LABEL,
  listPaperDocuments,
  listTopics,
  registerResearchPaper,
  type Citation,
  type DocumentScope,
  type ResearchCapabilities,
  type ResearchPaper,
  type TopicRead
} from "./api";
import { StudyDialog } from "./StudyDialog";
import { TopicCreateDialog } from "./TopicCreateDialog";
import { ComparisonTable } from "./ComparisonTable";
import { PaperReaderPage } from "./PaperReaderPage";
import { ResearchExecutionPage } from "./ResearchExecutionPage";
import { ResearchPlanPage } from "./ResearchPlanPage";
import { formatDate, stateTone } from "./TopicListPage";

export type ResearchSection = "dialog" | "reader" | "comparison" | "plan" | "execution" | "report";

const SECTION_LABEL: Record<ResearchSection, string> = {
  dialog: "研究对话",
  reader: "精读",
  comparison: "比较",
  plan: "计划",
  execution: "执行",
  report: "报告"
};

export function ResearchNavigation({
  topicId, revision, onBackToTopics, onSelectTopic
}: {
  topicId: string | null;
  revision: number;
  onBackToTopics: () => void;
  onSelectTopic: (id: string) => void;
}) {
  const [topics, setTopics] = useState<TopicRead[]>([]);
  useEffect(() => {
    const controller = new AbortController();
    void listTopics(controller.signal).then(setTopics).catch(() => undefined);
    return () => controller.abort();
  }, [topicId, revision]);

  return <nav className="research-navigation" aria-label="研究工作区">
    <button className="workspace-side-button" type="button" onClick={onBackToTopics}
      aria-current={!topicId ? "true" : undefined}><Folders/>全部专题</button>
    {topics.length ? <>
      <h3>专题</h3>
      {topics.map((topic) => (
        <button key={topic.id} className="workspace-side-button" type="button"
          title={topic.dialog_title || topic.title} aria-current={topic.id === topicId ? "true" : undefined}
          onClick={() => onSelectTopic(topic.id)}>
          <FileText/><span>{topic.dialog_title || topic.title}</span>
        </button>
      ))}
    </> : null}
  </nav>;
}

function SectionButtons({ section, onSectionChange }: {
  section: ResearchSection;
  onSectionChange: (section: ResearchSection) => void;
}) {
  return (Object.keys(SECTION_LABEL) as ResearchSection[]).filter(key => key !== "dialog" || section !== "dialog").map((key) => (
    <button className="workspace-side-button" key={key} type="button"
      aria-current={section === key ? "page" : undefined}
      onClick={() => onSectionChange(key)}>
      {SECTION_LABEL[key]}
    </button>
  ));
}

/**
 * Topic workspace: one persistent header and tab bar shared by reader,
 * comparison, plan, execution and report.
 */
export function ResearchWorkspace({
  topicId,
  onStudyComplete,
  onModelSettings,
  section,
  onSectionChange,
  onBackToTopics,
  onChooseLibraryPapers,
  capabilities
}: {
  topicId: string;
  onStudyComplete: () => void;
  onModelSettings: () => void;
  section: ResearchSection;
  onSectionChange: (section: ResearchSection) => void;
  onBackToTopics: () => void;
  onChooseLibraryPapers: (selection: LibraryTopicSelection) => void;
  capabilities: ResearchCapabilities | null;
}) {
  const [addingPapers, setAddingPapers] = useState(false);
  const [membershipNotice, setMembershipNotice] = useState("");
  const [topic, setTopic] = useState<TopicRead | null>(null);
  const [papers, setPapers] = useState<ResearchPaper[]>([]);
  const [documentOwners, setDocumentOwners] = useState<Map<string, string>>(new Map());
  const [scope, setScope] = useState<DocumentScope[]>([]);
  const [readyPaperIds, setReadyPaperIds] = useState<string[]>([]);
  const [selectedPaperId, setSelectedPaperId] = useState<string | null>(null);
  const [readerCitation, setReaderCitation] = useState<Citation | null>(null);
  const [returnSection, setReturnSection] = useState<"comparison" | "report" | null>(null);

  function openCitation(citation: Citation) {
    if (section === "comparison" || section === "report") setReturnSection(section);
    setSelectedPaperId(citation.paper_id);
    setReaderCitation(citation);
    onSectionChange("reader");
  }
  const [error, setError] = useState("");

  const reload = useCallback(async () => {
    try {
      const next = await getTopic(topicId);
      const loaded: ResearchPaper[] = [];
      const registrations = await Promise.allSettled(next.paper_ids.map((id) => registerResearchPaper(id)));
      for (const result of registrations) {
        if (result.status === "fulfilled") loaded.push(result.value);
      }
      setPapers(loaded);
      setScope(next.scope);
      setTopic(next);
      setSelectedPaperId((current) => current ?? loaded[0]?.id ?? null);
      setError("");
    } catch {
      setError("无法读取该研究专题。");
    }
  }, [topicId]);

  useEffect(() => {
    void reload();
  }, [reload]);

  const refreshScope = useCallback(async (isCurrent: () => boolean = () => true) => {
    const next: DocumentScope[] = [];
    const readyIds: string[] = [];
    const owners = new Map<string, string>();
    const documentsByPaper = await Promise.allSettled(papers.map((paper) => listPaperDocuments(paper.id)));
    documentsByPaper.forEach((result, index) => {
      if (result.status !== "fulfilled") return;
      const paperId = papers[index].id;
      for (const document of result.value) owners.set(document.id, paperId);
      const ready = result.value.find((item) => item.status === "READY" && item.active_index_id);
      if (ready?.active_index_id) {
        next.push({ document_id: ready.id, index_id: ready.active_index_id });
        readyIds.push(paperId);
      }
    });
    if (isCurrent()) {
      setDocumentOwners(owners);
      setScope(next);
      setReadyPaperIds(readyIds);
    }
  }, [papers]);

  const finishStudy = useCallback(() => {
    onStudyComplete();
    void refreshScope();
  }, [onStudyComplete, refreshScope]);

  useEffect(() => {
    let cancelled = false;
    void refreshScope(() => !cancelled);
    return () => {
      cancelled = true;
    };
  }, [refreshScope]);

  if (error) {
    return (
      <div className="empty-state" role="alert">
        {error}
        <p>
          <button className="btn ghost small" type="button" onClick={onBackToTopics}>
            返回研究专题
          </button>
        </p>
      </div>
    );
  }

  if (!topic) {
    return <div className="empty-state">正在读取研究专题…</div>;
  }

  const selectedPaper = papers.find((item) => item.id === selectedPaperId) ?? null;

  const choose = () => onChooseLibraryPapers({
    topicId: topic.id, title:topic.title, existingIds:papers.map(({candidate}) => candidate.id),
    capacity: Math.max(0, MAX_TOPIC_PAPERS - topic.paper_ids.length)
  });
  if (section === "dialog") {
    return <StudyDialog key={topic.id} topic={topic} papers={papers} onChoose={choose} onComplete={finishStudy}
      onModelSettings={onModelSettings}
      onRead={id => {setSelectedPaperId(id);setReaderCitation(null);onSectionChange("reader");}}
      tools={<SectionButtons section={section} onSectionChange={onSectionChange}/>}/>;
  }

  return (
    <div className="research-shell">
      <header className="research-head">
        <div className="research-head-inner">
          {section === "reader" && returnSection ? (
            <button className="text-button" type="button" onClick={() => onSectionChange(returnSection)}>
              ← 返回{SECTION_LABEL[returnSection]}
            </button>
          ) : null}
          <div>
            <h1 className="research-title">{topic.title}</h1>
            <p className="research-meta">
              <span>{papers.length} 篇论文</span>
              <span className="dot-sep">·</span>
              <span>
                {scope.length
                  ? `全文就绪 ${scope.length} 篇`
                  : scope.length === 0 && papers.length
                    ? "尚无全文"
                    : "待导入"}
              </span>
              {topic.latest_job_state ? (
                <>
                  <span className="dot-sep">·</span>
                  <span className={`status ${stateTone(topic.latest_job_state)}`}>
                    {JOB_STATE_LABEL[topic.latest_job_state]}
                  </span>
                </>
              ) : null}
              <span className="dot-sep">·</span>
              <span>更新于 {formatDate(topic.updated_at)}</span>
            </p>
          </div>
          <button className="btn ghost small" type="button" onClick={choose}>
            从论文库选文 →
          </button>
          <nav className="topic-tabs" aria-label="专题导航">
            <SectionButtons section={section} onSectionChange={onSectionChange} />
          </nav>
        </div>
      </header>

      {addingPapers ? <TopicCreateDialog topic={topic} onClose={() => setAddingPapers(false)} onCreated={() => {
        setAddingPapers(false);
        setMembershipNotice("论文已加入，计划待更新");
        void reload();
      }} /> : null}
      <div className="research-body">
        {membershipNotice ? <div className="notice" role="status">{membershipNotice}</div> : null}
        {section === "reader" ? (
          <PaperReaderPage
            paper={selectedPaper}
            papers={papers}
            initialCitation={readerCitation}
            onSelectPaper={(id) => {
              setReaderCitation(null);
              setSelectedPaperId(id);
            }}
            onAddTopicPaper={() => setAddingPapers(true)}
            onDocumentsChange={refreshScope}
            capabilities={capabilities}
          />
        ) : null}

        {section === "comparison" ? (
          <ComparisonTable
            topicId={topic.id}
            documentOwners={documentOwners}
            scope={scope}
            papers={papers}
            onOpenCitation={openCitation}
          />
        ) : null}

        {section === "plan" ? (
          <ResearchPlanPage
            topic={topic}
            papers={papers}
            readyPaperIds={readyPaperIds}
            onTopicChange={setTopic}
            capabilities={capabilities}
            onOpenExecution={() => onSectionChange("execution")}
          />
        ) : null}

        <ResearchExecutionPage
          papers={papers}
          visible={section === "execution" || section === "report"}
          showReport={section === "report"}
          topic={topic}
          onRunFinished={reload}
          onOpenReport={() => onSectionChange("report")}
          onOpenComparison={() => onSectionChange("comparison")}
          onOpenCitation={openCitation}
        />
      </div>
    </div>
  );
}
