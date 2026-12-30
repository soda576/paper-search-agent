import type { PaperCandidate } from "./api";

export function BookCover({ paper }: { paper: PaperCandidate }) {
  const cell = Array.from(paper.id).reduce((sum, char) => sum + char.charCodeAt(0), 0) % 6;
  return <span className="shelf-book" data-paper-id={paper.id} data-tint={cell} aria-hidden="true"
    style={{ backgroundPosition: `${cell % 3 * 50}% ${cell > 2 ? 100 : 0}%` }}>
    <small>ScholarOwl</small>
    <strong>{paper.title}</strong>
  </span>;
}
