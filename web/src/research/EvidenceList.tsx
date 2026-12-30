import type { Claim, Citation, EvidenceAnswer } from "./api";

/**
 * Renders a validated answer as claims plus citations.
 *
 * The answer text is never rendered as free prose: the model only proposes
 * claims, and any claim whose citation failed validation was already removed
 * server-side. Each citation is a keyboard-focusable button.
 */
export function EvidenceList({
  answer,
  onOpenCitation,
  activeCitationId
}: {
  answer: EvidenceAnswer;
  onOpenCitation: (citation: Citation) => void;
  activeCitationId?: string | null;
}) {
  const citationById = new Map(answer.citations.map((item) => [item.id, item]));

  return (
    <div className="evidence-list">
      <div className="answer-status">
        <span className={`status ${answerTone(answer)}`}>{answerStatusLabel(answer)}</span>
        <span className="answer-basis">依据：{basisLabel(answer.basis)}</span>
      </div>

      {answer.claims.length === 0 ? (
        <div className="notice">暂无可核对的结论</div>
      ) : (
        answer.claims.map((claim) => (
          <ClaimBlock
            key={claim.id}
            claim={claim}
            citationById={citationById}
            onOpenCitation={onOpenCitation}
            activeCitationId={activeCitationId}
          />
        ))
      )}

      {answer.missing_evidence.length ? (
        <div className="notice info">
          <strong>仍缺少的证据</strong>
          <ul style={{ margin: "6px 0 0", paddingLeft: "18px" }}>
            {answer.missing_evidence.map((item, index) => (
              <li key={`${item}-${index}`}>{item}</li>
            ))}
          </ul>
        </div>
      ) : null}
    </div>
  );
}

export function ClaimBlock({
  claim,
  citationById,
  onOpenCitation,
  activeCitationId
}: {
  claim: Claim;
  citationById: Map<string, Citation>;
  onOpenCitation: (citation: Citation) => void;
  activeCitationId?: string | null;
}) {
  return (
    <div className={`claim ${claimClass(claim)}`}>
      <span className="claim-kind">{claimKindLabel(claim.kind)}</span>
      {claim.text}
      {claim.citation_ids.length ? (
        <div style={{ marginTop: "5px" }}>
          {claim.citation_ids.map((citationId) => {
            const citation = citationById.get(citationId);
            if (!citation) return null;
            return (
              <button
                key={citationId}
                type="button"
                className="cite"
                aria-pressed={activeCitationId === citationId}
                onClick={() => onOpenCitation(citation)}
              >
                [{citation.page} 页]
              </button>
            );
          })}
        </div>
      ) : null}
    </div>
  );
}

export function CitationCard({
  citation,
  onOpen
}: {
  citation: Citation;
  onOpen: () => void;
}) {
  return (
    <div className="citation-card">
      <div className="action-head">
        <span>第 {citation.page} 页</span>
        <span className="dot-sep">·</span>
        <span>{citation.source_kind === "PAGE_IMAGE" ? "页面图像" : "正文段落"}</span>
      </div>
      {citation.quoted_span ? <blockquote className="quote">{citation.quoted_span}</blockquote> : null}
      <button className="btn ghost small source-open" type="button" onClick={onOpen}>
        打开原文
      </button>
    </div>
  );
}

export function answerStatusLabel(answer: EvidenceAnswer): string {
  if (answer.status === "ANSWERED") return "已回答";
  if (answer.status === "PARTIAL") return "部分回答";
  return "证据不足";
}

export function answerTone(answer: EvidenceAnswer): string {
  if (answer.status === "ANSWERED") return "ready";
  if (answer.status === "PARTIAL") return "pending";
  return "failed";
}

export function basisLabel(basis: EvidenceAnswer["basis"]): string {
  if (basis === "FULL_TEXT") return "全文";
  if (basis === "PAGE_IMAGE") return "页面图像";
  return "全文与图像";
}

function claimClass(claim: Claim): string {
  if (claim.kind === "SYSTEM_INFERENCE") return "inference";
  if (claim.kind === "AUTHOR_LIMITATION") return "limitation";
  return "";
}

export function claimKindLabel(kind: Claim["kind"]): string {
  if (kind === "SYSTEM_INFERENCE") return "系统推断";
  if (kind === "AUTHOR_LIMITATION") return "作者局限";
  return "论文陈述";
}
