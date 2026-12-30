import { useRef, useState } from "react";

import { ApiError } from "./api";

export function cleanAbstract(value: string | null): string {
  return value?.replace(/<\/?[a-z][\w:.-]*(?:\s+[^<>]*?)?\s*\/?>/gi, " ").replace(/\s+/g, " ").trim() || "暂无摘要";
}

export function AbstractText({
  abstract, onTranslate
}: { abstract: string; onTranslate?: () => Promise<string> }) {
  const [translation, setTranslation] = useState("");
  const [showTranslation, setShowTranslation] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const inFlight = useRef(false);

  async function translate() {
    if (inFlight.current || !onTranslate) return;
    inFlight.current = true;
    setLoading(true);
    setError("");
    try {
      setTranslation(await onTranslate());
    } catch (caught) {
      setError(caught instanceof ApiError && caught.code === "TRANSLATION_UNAVAILABLE"
        ? "请先在设置中配置大模型。"
        : "翻译未完成，请重试。");
    } finally {
      inFlight.current = false;
      setLoading(false);
    }
  }

  return (
    <div className="abstract-reading">
      <p>{cleanAbstract(abstract)}</p>
      {onTranslate ? (
        <div className="abstract-translation">
          {translation ? (
            <button className="btn ghost small" type="button" aria-expanded={showTranslation}
              onClick={() => setShowTranslation((visible) => !visible)}>
              {showTranslation ? "收起译文" : "查看译文"}
            </button>
          ) : (
            <button className="btn ghost small" type="button" disabled={loading} onClick={() => void translate()}>
              {loading ? <><span className="search-spinner" aria-hidden="true" />翻译中…</> : "翻译"}
            </button>
          )}
          {error ? <p role="alert" className="paper-inline-error">{error}</p> : null}
          {showTranslation ? <div className="abstract-translation-body" aria-label="中文译文">{translation}</div> : null}
        </div>
      ) : null}
    </div>
  );
}
