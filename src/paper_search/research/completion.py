"""Check compound task coverage using only already-validated evidence."""

import asyncio
import json
import re
from dataclasses import replace
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic.json_schema import SkipJsonSchema

from paper_search.research.budget import BudgetExhausted, JobCancelled
from paper_search.research.evidence import quote_is_substring
from paper_search.research.models import SourceKind
from paper_search.research.providers import ProviderFailed, ProviderUnavailable


class RequirementReview(BaseModel):
    requirement_id: str
    complete: bool = False
    supported: bool = False
    claim_ids: list[str] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    items: SkipJsonSchema[list["CoverageItem"]] = Field(default_factory=list)
    witnesses: SkipJsonSchema[list["AnswerWitness"]] = Field(default_factory=list)
    verification_errors: list[str] = Field(default_factory=list)


class CoverageItem(BaseModel):
    subject: str = Field(min_length=1, description="Semantic subject label; may paraphrase the answer")
    target: str = Field(min_length=1, description="Semantic target label; may paraphrase shared wording")


class AnswerWitness(BaseModel):
    item_index: int = Field(ge=0)
    claim_id: str
    answer_quote: str = Field(min_length=1)
    relation: str = Field(min_length=1,
                          description="Semantic relation label; any language, not a text anchor")
    subject_quote: str = Field(default="", description="Exact subject fragment inside answer_quote")
    target_quote: str = Field(default="", description="Exact target fragment; shared prefix need not repeat")
    relation_quote: str = Field(default="", description="Exact predicate fragment inside answer_quote")
    mapping: Literal["DIRECT", "SHARED", "RESPECTIVE"] = "DIRECT"


class ClaimSupportReview(BaseModel):
    claim_id: str
    supported: bool
    context_chunk_ids: list[str] = Field(default_factory=list)
    reason: str = ""


class CompletionReview(BaseModel):
    claim_reviews: list[ClaimSupportReview] = Field(default_factory=list)
    rejected_claim_ids: list[str] = Field(default_factory=list)
    unverified_claim_ids: list[str] = Field(default_factory=list)
    requirements: list[RequirementReview] = Field(default_factory=list)
    complete: bool = False
    missing_evidence: list[str] = Field(default_factory=list)
    claim_ids: list[str] = Field(default_factory=list)
    verification_errors: list[str] = Field(default_factory=list)


class _SourceBindingClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str
    supported: bool
    citation_ids: list[str]
    reason: str = ""


def _citation_in_context(citation, item):
    if (citation.source_kind is not SourceKind.TEXT_CHUNK
            or not all(str(getattr(citation, field)) == str(item[field]) for field in
                       ("paper_id", "document_id", "index_id", "chunk_id", "page"))
            or citation.span_start is None or citation.span_end is None
            or not item["span_start"] <= citation.span_start < citation.span_end <= item["span_end"]
            or not citation.quoted_span):
        return False
    start = citation.span_start - item["span_start"]
    end = citation.span_end - item["span_start"]
    return quote_is_substring(citation.quoted_span, item["text"][start:end])


async def _review_source_bindings(pending, model, ctx, observer):
    """Recheck concrete quotes once; never infer short-quote support from a chunk."""
    if not pending:
        return {}
    callback = observer or ctx.model_attempt_observer

    def observe(payload):
        if callback:
            callback({**payload, "review_phase": "source_binding_review",
                      "semantic_support_rechecked": True})

    try:
        ctx.require_time()
        if not ctx.ledger.can_afford(model_calls=1, http_requests=1):
            return {}
        reservation = ctx.ledger.reserve_correction()
        ctx.ledger.settle(reservation)
        result = await model.generate([{"role": "user", "content": (
            "Recheck source support for each fixed claim using ONLY the concrete quoted_span "
            "of the supplied citation attachments and candidates. A valid location does not "
            "prove support. No full chunks or outside knowledge may supply missing facts. "
            "Return only {claim_id,supported,citation_ids,reason} for the fixed claim. "
            "Select only existing citation IDs whose exact quotes jointly support the ENTIRE "
            "unchanged claim, including both sides of cross-paper relations. Each original "
            "required context chunk must have a selected quote. If these quotes cannot support "
            "the whole claim, return supported=false. Do not rewrite any claim, quote or source.\n"
            + json.dumps(pending[0], ensure_ascii=False)
        )}], _SourceBindingClaim, replace(
            ctx, allow_output_recovery=False, structured_generation=True,
            model_attempt_observer=observe,
        ))
        ctx.require_time()
        patch = _SourceBindingClaim.model_validate(result.output)
        if patch.claim_id != pending[0]["claim_id"]:
            return {}
        return {patch.claim_id: patch}
    except (ProviderFailed, ProviderUnavailable, ValidationError, BudgetExhausted,
            JobCancelled, asyncio.CancelledError):
        return {}


def _direct_local_errors(quote, fragments, peers):
    """Validate the local subject/target/predicate envelope."""
    def spans(fragment):
        return [m.span() for m in re.finditer(re.escape(fragment), quote)] if fragment else []

    subjects, targets, predicates = [spans(fragment) for fragment in fragments]
    if not all((subjects, targets, predicates)):
        return ["DIRECT subject/target/predicate is missing from answer_quote"]
    peer_spans = [span for peer in peers for fragment in peer[:2] for span in spans(fragment)]
    errors = set()
    for subject in subjects:
        for target in targets:
            for predicate in predicates:
                own = (subject, target, predicate)
                left, right = min(s[0] for s in own), max(s[1] for s in own)
                boundaries = re.findall(r"[;；。!?！？\n]|\.(?:\s|$)", quote[left:right])
                intervening = [s for s in peer_spans if left < s[0] < right
                               and not any(a <= s[0] and s[1] <= b for a, b in (subject, target))]
                if not boundaries and not intervening:
                    return []
                if boundaries:
                    errors.add(f"DIRECT anchor envelope crosses boundary {boundaries!r}")
                if intervening:
                    errors.add("DIRECT anchor envelope contains intervening peer anchors: "
                               + repr(sorted({quote[a:b] for a, b in intervening})))
    return sorted(errors)


def _answer_anchors(witness, item):
    anchors = (witness.subject_quote, witness.target_quote, witness.relation_quote)
    if any(anchors):
        return (*anchors, witness.mapping) if all(anchors) else None
    # Legacy JSON is readable. Normalize only literal subject/target pairs;
    # narrow or paraphrased fragments stay pending rather than inventing text.
    quote = witness.answer_quote
    if item.subject not in quote or item.target not in quote:
        return None
    a, b = quote.index(item.subject), quote.index(item.target)
    bridge = quote[a + len(item.subject):b] if a < b else quote[b + len(item.target):a]
    predicate = witness.relation if witness.relation in quote else bridge.strip(" ，,;；:：()（）=")
    mapping = "RESPECTIVE" if any(s in quote.casefold() for s in ("分别", "respectively")) else "DIRECT"
    return (item.subject, item.target, predicate, mapping) if predicate else None


def _expand_respective_group(check):
    if len(check.witnesses) != 1 or len(check.items) < 2:
        return
    witness = check.witnesses[0]
    if witness.mapping != "RESPECTIVE" or witness.item_index != 0:
        return
    subjects = re.split(r"\s*(?:、|，|,|和|及|\band\b)\s*", witness.subject_quote)
    targets = re.split(r"\s*(?:、|，|,|和|及|\band\b)\s*", witness.target_quote)
    if len(subjects) != len(check.items) or len(targets) != len(check.items):
        return
    # Only literal, uniquely ordered parts may be derived. Shared target
    # prefixes can be omitted in later list members, never invented as anchors.
    for item, subject, target in zip(check.items, subjects, targets, strict=True):
        if (subject != item.subject or not target or not item.target.endswith(target)
                or subjects.count(subject) != 1 or targets.count(target) != 1):
            return
    check.witnesses = [witness.model_copy(update={
        "item_index": i, "subject_quote": subject, "target_quote": target,
    }) for i, (subject, target) in enumerate(zip(subjects, targets, strict=True))]


def _witnesses_cover(check, valid_claims, required_papers, *, reviewed=False):
    """Check expressed coverage; semantic inventory/support still belong to the reviewer."""
    _expand_respective_group(check)
    if not check.items or len(check.witnesses) != len(check.items):
        return False
    if {w.item_index for w in check.witnesses} != set(range(len(check.items))):
        return False
    witnessed_papers = set()
    anchored = [_answer_anchors(w, check.items[w.item_index]) for w in check.witnesses]
    if not all(anchored):
        return False
    for witness, anchors in zip(check.witnesses, anchored, strict=True):
        claim = valid_claims.get(witness.claim_id)
        if claim is None or witness.claim_id not in check.claim_ids:
            return False
        quote = witness.answer_quote
        if not quote:
            return False
        item = check.items[witness.item_index]
        subject, target, predicate, mapping = anchors
        # A reviewed Chinese continuation can inherit the explicit subject
        # of its immediately preceding clause. Keep the original quote intact.
        prefix = claim["text"].partition(quote)[0]
        continuation = (reviewed and mapping == "DIRECT" and quote.startswith(("利用", "采用", "通过"))
                        and predicate in quote and target in quote and bool(re.fullmatch(
                            re.escape(item.subject) + r"[^，：。！？；\n]{1,64}[，：]", prefix)))
        if continuation and subject == item.subject:
            quote = prefix + quote
        if (quote not in claim["text"] or subject == target or predicate in (subject, target)
                or not all(part and part in quote for part in (subject, target, predicate))):
            return False
        for position, label in enumerate((item.subject, item.target)):
            if (label in claim["text"] and label not in anchors[position] and anchors[position] not in label
                    and ((position == 0 and not continuation) or label in quote
                         or any(peer[position] == label for peer in anchored))):
                return False
        papers = {source["paper_id"] for source in claim["sources"]}
        if required_papers and (not papers or not papers.issubset(required_papers)):
            return False
        if claim["kind"] == "SYSTEM_INFERENCE" and not required_papers.issubset(papers):
            return False
        witnessed_papers.update(papers)
        peers = [(w, a) for w, a in zip(check.witnesses, anchored, strict=True)
                 if w.claim_id == witness.claim_id and a[0] != subject and a[0] in quote]
        if mapping == "SHARED":
            if any(a[1] != target or check.items[w.item_index].target != item.target for w, a in peers):
                return False
        elif mapping == "RESPECTIVE":
            group = [anchors, *(a for _, a in peers)]
            target_start = quote.index(predicate) + len(predicate)
            if (not any(marker in quote.casefold() for marker in ("分别", "respectively"))
                    or any(quote.find(a[1], target_start) < 0 for a in group)
                    or sorted(group, key=lambda a: quote.index(a[0])) !=
                    sorted(group, key=lambda a: quote.index(a[1], target_start))):
                return False
        else:
            if _direct_local_errors(quote, (subject, target, predicate), [a for _, a in peers]):
                return False
    return required_papers.issubset(witnessed_papers)


def requires_completion_review(question: str) -> bool:
    text = question.casefold()
    return any(word in text for word in (
        "并说明", "并解释", "分别作用", "每个", "每项", "以及", "区分", "；",
        " and ", " each ", " respectively", "量表", "名称关系", "名称差异",
    )) or text.count("？") + text.count("?") > 1


async def review_completion(
    question, claims, citations, model, ctx, *, requirements=(), constraints=(),
    paper_titles=None, observer=None, source_context=None, validated_citations=None,
) -> CompletionReview:
    if model is None or not claims or not citations:
        return CompletionReview(missing_evidence=["没有可用于核查完整问题的已验证证据"])
    known = {str(c.id): c for c in citations}
    evidence = [
        {"id": str(claim.id), "text": claim.text, "kind": claim.kind.value,
         "sources": [known[str(ref)].model_dump(mode="json")
                     for ref in claim.citation_ids if str(ref) in known]}
        for claim in claims
    ]
    messages = [{"role": "user", "content": (
            "Check source support independently from answer coverage. The claims below "
            "have valid citation locations but are NOT yet semantically verified. "
            "Check whether the evidence answers EVERY part of the question. "
            "Do not answer the question, add facts, or use outside knowledge. "
            "Judge support from each claim’s actual sources[].quoted_span attachments. Locked "
            "context supplies headings and disambiguation only; unattached text cannot support "
            "a claim. context_chunk_ids must name chunks with actual supporting attachments. "
            "Use the supplied locked original context including section headings. Do not confuse "
            "implementation settings, stability experiments, or model-size analyses. For EVERY "
            "claim return claim_reviews {claim_id,supported,context_chunk_ids,reason}. "
            "supported requires the claimed setting and relation, not merely an entity mentioned "
            "in a quote. Mark contradictions/unsupported claims false and explain why. "
            "Dataset names alone do not answer dataset/scale pairings or name relationships. "
            "For requests for all items, verify complete per-paper coverage. "
            "List specific unanswered parts in missing_evidence. Set complete=true only "
            "when none remain, and name the supplied claim ids supporting completion.\n"
            "For each answer requirement return requirement_id, complete, supported, claim_ids "
            "and missing_evidence. supported means the cited quotes semantically support those claims; "
            "a valid quote location alone is insufficient. Complete means the whole requirement, "
            "including all requested items and roles, is covered. Constraints restrict answers "
            "and must never become new research goals. Cross-paper relationships are inferences "
            "and require evidence from both sides.\n"
            "Separate answer coverage from source support. Quotes are evidence, never a substitute "
            "for words missing from claim.text. Judge whether the actual answer text explicitly "
            "covers every requested item, pairing, mechanism and purpose for each paper. "
            "Derive the full requested coverage from the question and sources, not just the "
            "available claims. Names alone or grouped roles without clear correspondence do "
            "not answer a requested relation. Accept semantically equivalent wording and "
            "clearly ordered respectively clauses. Require actual roles of the same local relation, "
            "not a subject from one clause and a predicate from another. Missing answers and unsupported "
            "facts must remain explicit gaps.\n"
            f"Requirements: {json.dumps([r.model_dump(mode='json') for r in requirements])}"
            "\n"
            f"Constraints: {json.dumps(list(constraints), ensure_ascii=False)}\n"
            f"Question: {question}\nPaper identities: {json.dumps(paper_titles or {}, ensure_ascii=False)}\n"
            f"Locked source context:\n{json.dumps(list(source_context or ()), ensure_ascii=False)}\n"
            f"Evidence:\n{json.dumps(evidence, ensure_ascii=False)}"
        )}]
    try:
        result = await model.generate(messages, CompletionReview, replace(
            ctx, allow_output_recovery=False, structured_generation=True,
            model_attempt_observer=lambda payload: (observer or ctx.model_attempt_observer)(
                {**payload, "review_phase": "source_review"}
            ) if (observer or ctx.model_attempt_observer) else None,
        ))
        ctx.require_time()
        review = CompletionReview.model_validate(result.output).model_copy(deep=True)
    except (ProviderFailed, ProviderUnavailable, ValidationError, BudgetExhausted) as error:
        code = f"BUDGET_EXHAUSTED:{error.kind}" if isinstance(error, BudgetExhausted) else getattr(
            error, "code", "MODEL_OUTPUT_INVALID"
        )
        return CompletionReview(unverified_claim_ids=[str(c.id) for c in claims], verification_errors=[
            f"完整性核查未通过：{code}"
        ])
    original = review.model_copy(deep=True)
    claim_texts = {e["id"]: e["text"] for e in evidence}
    corrections_before = ctx.ledger.usage.corrections
    checked = await _validate_completion_review(
        review, requirements, evidence, claims, known, source_context, validated_citations,
        model, ctx, observer, allow_source_repair=True,
    )
    # Only a structural contradiction in an otherwise complete semantic review
    # earns this one correction. Never turn known factual gaps into formatting.
    if (not requirements or source_context is None or not original.complete
            or ctx.ledger.usage.corrections != corrections_before
            or original.missing_evidence or original.verification_errors
            or original.rejected_claim_ids or original.unverified_claim_ids
            or checked.complete or not checked.verification_errors or checked.missing_evidence
            or checked.rejected_claim_ids or checked.unverified_claim_ids
            or any(not set(r.claim_ids).issubset(claim_texts) for r in original.requirements)
            or any(w.answer_quote == claim_texts.get(w.claim_id) and w.target_quote
                   and w.target_quote not in w.answer_quote
                   for r in original.requirements for w in r.witnesses)
            or len(original.requirements) != len(requirements)
            or {r.requirement_id for r in original.requirements} != {r.id for r in requirements}
            or any(not r.complete or not r.supported or r.missing_evidence
                   or r.verification_errors for r in original.requirements)):
        return checked
    callback = observer or ctx.model_attempt_observer
    try:
        ctx.require_time()
        if not ctx.ledger.can_afford(model_calls=1, http_requests=1):
            return checked
        reservation = ctx.ledger.reserve_correction()
        ctx.ledger.settle(reservation)
        result = await model.generate([*messages, {"role": "user", "content": (
            "Perform one coherent semantic completion review again from ALL the unchanged "
            "question, requirements, constraints, claims and attached sources above. The first "
            "review claimed full support and coverage but review structure validation failed. "
            "Re-evaluate source support and actual answer coverage together. Return a full "
            "CompletionReview with valid requirement and claim IDs. Keep every original "
            "requirement ID and scope. Never rewrite "
            "claims/IDs, citations or sources. Missing answers, unsupported facts and uncertainty "
            "must remain explicit; do not force completion.\nFirst review:\n"
            + original.model_dump_json() + "\nValidation errors:\n"
            + json.dumps(checked.verification_errors, ensure_ascii=False)
        )}], CompletionReview, replace(
            ctx, allow_output_recovery=False, structured_generation=True,
            model_attempt_observer=lambda payload: callback({
                **payload, "review_phase": "coherent_completion_review",
                "semantic_support_rechecked": True,
            }) if callback else None,
        ))
        ctx.require_time()
        candidate = CompletionReview.model_validate(result.output).model_copy(deep=True)
    except (ProviderFailed, ProviderUnavailable, ValidationError, BudgetExhausted,
            JobCancelled, asyncio.CancelledError):
        return checked
    return await _validate_completion_review(
        candidate, requirements, evidence, claims, known, source_context, validated_citations,
        model, ctx, observer, allow_source_repair=False,
    )


async def _validate_completion_review(
    review, requirements, evidence, claims, known, source_context, validated_citations,
    model, ctx, observer, *, allow_source_repair,
):
    """Consume both semantic reviews with the same source and coverage guards."""
    # Bind semantic judgments to actual supplied chunks from the cited paper and
    # index. The model still decides support; code prevents context substitution.
    known_claims = {item["id"]: item for item in evidence}
    context = {item["chunk_id"]: item for item in (source_context or ())}
    review.rejected_claim_ids = list(dict.fromkeys(review.rejected_claim_ids))
    review.unverified_claim_ids = list(dict.fromkeys(review.unverified_claim_ids))
    if (len(review.claim_ids) != len(set(review.claim_ids))
            or not set(review.claim_ids).issubset(known_claims)
            or any(r.claim_id not in known_claims for r in review.claim_reviews)):
        review.verification_errors.append("声明审查标识无效")
    if source_context is not None:
        pending = []
        binding_candidates = {}
        for cid, claim in known_claims.items():
            matches = [r for r in review.claim_reviews if r.claim_id == cid]
            if len(matches) != 1:
                review.unverified_claim_ids.append(cid)
                continue
            check = matches[0]
            if cid in review.rejected_claim_ids or cid in review.unverified_claim_ids:
                continue
            if not check.supported:
                review.rejected_claim_ids.append(cid)
                continue
            sources = {(s["paper_id"], s["document_id"], s["index_id"]) for s in claim["sources"]}
            supplied = {tuple(context[key][field] for field in ("paper_id", "document_id", "index_id"))
                        for key in check.context_chunk_ids if key in context}
            if (not check.context_chunk_ids or not set(check.context_chunk_ids).issubset(context)
                    or supplied != sources):
                review.unverified_claim_ids.append(cid)
                continue
            if validated_citations is not None:
                candidates = {str(c.id): c for c in validated_citations
                              if str(c.id) in known and c == known[str(c.id)]
                              and any(_citation_in_context(c, context[key])
                                     for key in check.context_chunk_ids)}
                attached = {s["id"] for s in claim["sources"]}
                missing = [key for key in check.context_chunk_ids if not any(
                    ref in attached and _citation_in_context(c, context[key])
                    for ref, c in candidates.items())]
                if not missing:
                    continue
                if not allow_source_repair:
                    review.unverified_claim_ids.append(cid)
                    continue
                # A full-chunk attachment preserves the original exact-span path.
                exact = [next((c for c in candidates.values() if
                               _citation_in_context(c, context[key])
                               and c.span_start == context[key]["span_start"]
                               and c.span_end == context[key]["span_end"]
                               and quote_is_substring(context[key]["text"], c.quoted_span)), None)
                         for key in missing]
                if all(exact):
                    original = next(c for c in claims if str(c.id) == cid)
                    original.citation_ids.extend(c.id for c in exact if c.id not in original.citation_ids)
                    claim["sources"] = [known[str(ref)].model_dump(mode="json")
                                        for ref in original.citation_ids if str(ref) in known]
                    continue
                review.unverified_claim_ids.append(cid)
                if not all(any(_citation_in_context(c, context[key]) for c in candidates.values())
                           for key in missing):
                    continue
                binding_candidates[cid] = candidates
                pending.append({"claim_id": cid, "text": claim["text"],
                                "required_context_chunk_ids": check.context_chunk_ids,
                                "attachments": claim["sources"],
                                "candidates": [c.model_dump(mode="json") for ref, c in candidates.items()
                                               if ref not in attached]})
        patches = (await _review_source_bindings(pending, model, ctx, observer)
                   if allow_source_repair else {})
        for cid, patch in patches.items():
            candidates = binding_candidates[cid]
            selected = set(patch.citation_ids)
            check = next(r for r in review.claim_reviews if r.claim_id == cid)
            if (not selected or len(selected) != len(patch.citation_ids)
                    or not selected.issubset(candidates)):
                continue
            chosen = [candidates[ref] for ref in patch.citation_ids]
            if (not all(any(_citation_in_context(c, context[key]) for c in chosen)
                        for key in check.context_chunk_ids)
                    or {str(c.paper_id) for c in chosen} !=
                    {s["paper_id"] for s in known_claims[cid]["sources"]}):
                continue
            review.unverified_claim_ids.remove(cid)
            if not patch.supported:
                check.supported = False
                check.reason = patch.reason or "具体引文不支持完整声明"
                review.rejected_claim_ids.append(cid)
                continue
            original = next(c for c in claims if str(c.id) == cid)
            original.citation_ids.extend(c.id for c in chosen if c.id not in original.citation_ids)
            known_claims[cid]["sources"] = [known[str(ref)].model_dump(mode="json")
                                           for ref in original.citation_ids if str(ref) in known]
        if review.unverified_claim_ids:
            review.verification_errors.append("声明来源语义审查未完成")
        if review.rejected_claim_ids:
            review.missing_evidence.extend(
                f"声明不受来源支持：{r.reason or r.claim_id}" for r in review.claim_reviews
                if r.claim_id in review.rejected_claim_ids)
        if review.rejected_claim_ids or review.unverified_claim_ids:
            review.complete = False
    if requirements:
        valid_claims = {item["id"]: item for item in evidence if item["sources"]}
        checks = []
        gaps = list(review.missing_evidence)
        errors = list(review.verification_errors)
        if (len(review.requirements) != len(requirements)
                or {r.requirement_id for r in review.requirements} != {r.id for r in requirements}):
            errors.append("要求审查标识缺失、重复或越范围")
        for requirement in requirements:
            matches = [r for r in review.requirements if r.requirement_id == requirement.id]
            check = matches[0] if len(matches) == 1 else RequirementReview(requirement_id=requirement.id)
            ids = set(check.claim_ids)
            required_papers = {str(p) for p in requirement.paper_ids}
            claim_papers = [{source["paper_id"] for source in valid_claims[cid]["sources"]}
                            for cid in ids if cid in valid_claims]
            papers = set().union(*claim_papers)
            invalid = (len(matches) != 1 or not ids or len(ids) != len(check.claim_ids)
                       or not ids.issubset(valid_claims))
            if invalid:
                check.verification_errors.append("要求审查标识无效，完整性核验待完成")
            if (not required_papers.issubset(papers)
                    or (required_papers and any(not p.issubset(required_papers) for p in claim_papers))
                    or any(valid_claims[cid]["kind"] == "SYSTEM_INFERENCE"
                           and not required_papers.issubset(
                               {s["paper_id"] for s in valid_claims[cid]["sources"]})
                           for cid in ids if cid in valid_claims)):
                # A missing review row or a broken witness link is a validation gap,
                # not proof that the original research evidence is missing.
                if not invalid:
                    errors_for_scope = (check.verification_errors if check.items or check.witnesses
                                        else check.missing_evidence)
                    errors_for_scope.append("回答未覆盖要求的论文范围或引用了范围外论文")
            if len(matches) != 1:
                check.verification_errors.append("缺少唯一的要求审查结果")
            rejected = ids.intersection(review.rejected_claim_ids)
            unverified = ids.intersection(review.unverified_claim_ids)
            if rejected:
                check.supported = False
                check.missing_evidence.append("回答包含不受原段落支持的声明")
            if unverified:
                check.verification_errors.append("声明来源语义审查未完成")
            # Older reviews may include explicit literal pairings. Check their
            # correspondence when supplied; semantic labels alone are not anchors.
            if (check.items or check.witnesses) and not _witnesses_cover(
                check, valid_claims, required_papers, reviewed=source_context is not None and not unverified,
            ):
                check.verification_errors.append("逐项证据与回答中的对应关系不一致")
            if invalid or not check.supported or check.missing_evidence or check.verification_errors:
                check.complete = False
            check.claim_ids = [cid for cid in check.claim_ids if cid in valid_claims]
            if not check.claim_ids:
                check.supported = False
            if not check.complete:
                if not check.verification_errors:
                    check.missing_evidence = check.missing_evidence or [requirement.description]
                gaps.extend(f"{requirement.id}: {gap}" for gap in check.missing_evidence)
            errors.extend(f"{requirement.id}: {error}" for error in check.verification_errors)
            checks.append(check)
        review.requirements = checks
        if ("complete" not in review.model_fields_set
                and checks and all(c.items and c.witnesses and c.complete for c in checks)):
            review.complete = True
        if not review.complete and all(check.complete for check in checks) and not gaps and not errors:
            errors.append("整体完整性结论与逐项审查矛盾，核验待完成")
        review.complete = (review.complete and all(check.complete for check in checks)
                           and not review.rejected_claim_ids and not review.unverified_claim_ids
                           and not gaps and not errors)
        review.missing_evidence = gaps
        review.verification_errors = errors
        review.claim_ids = list(dict.fromkeys(cid for c in checks for cid in c.claim_ids
                                             if cid in valid_claims and cid not in
                                             review.rejected_claim_ids + review.unverified_claim_ids))
        return review
    valid = {item["id"] for item in evidence if item["sources"]}
    if (review.complete and (review.missing_evidence or not review.claim_ids
                             or not set(review.claim_ids).issubset(valid))):
        review.complete = False
        review.verification_errors.append("完整性核验结构缺少对应的有效证据")
    if not review.complete and not review.missing_evidence and not review.verification_errors:
        review.missing_evidence.append("已取得的证据尚未覆盖完整问题")
    return review
