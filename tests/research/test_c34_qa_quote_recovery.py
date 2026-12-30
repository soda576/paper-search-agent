"""Offline C33 provider replay; scripted repairs prove format recovery, not model accuracy."""
import asyncio
import copy
import json
import os
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from paper_search.research.budget import BudgetLedger
from paper_search.research.evidence import audit_draft, validate_citation
from paper_search.research.models import (
    DocumentScope,
    JobKind,
    JobState,
    ResearchBudget,
    ResearchJobRead,
    RetrievalResult,
    RetrievedPassage,
)
from paper_search.research.providers import OpenAICompatibleResearchModel
from paper_search.research.qa import AnswerDraft, QAService
from paper_search.research.repository import ResearchRepository
from tests.research import fakes
from tests.research.replay import load_replay


@pytest.fixture
def replay(tmp_path):
    data = load_replay(Path(__file__).parent / 'fixtures/c34-qa-replay.json')
    repo = ResearchRepository(str(tmp_path / 'research.sqlite3'))
    repo.migrate()
    with repo.transaction() as conn:
        for table, rows in data['tables'].items():
            for row in rows:
                keys = list(row)
                conn.execute(f"INSERT INTO {table} ({','.join(keys)}) "
                             f"VALUES ({','.join('?' for _ in keys)})", list(row.values()))
    scope = [DocumentScope.model_validate(s) for s in data['scope']]
    passages = []
    for chunk_id in data['chunk_ids']:
        chunk = repo.chunk(chunk_id)
        document_id, paper_id = repo.index_owner(chunk.index_id)
        passages.append(RetrievedPassage(chunk=chunk, document_id=document_id,
                                         paper_id=paper_id, fusion_score=1))
    return repo, scope, passages, data


class Index:
    def __init__(self, passages):
        self.passages, self.queries = passages, []

    async def retrieve(self, query, scope, ctx, **kwargs):
        self.queries.append(query)
        return RetrievalResult(query=query, scope=scope, passages=self.passages, status='EVIDENCE_FOUND')

    def expand_context(self, retrieval, limit, **kwargs):
        assert limit == 8
        return retrieval


def choice_response(body, original, proposed, passages):
    """Adapt scripted full drafts to the internal choices protocol only."""
    from paper_search.research.evidence import locate_span

    content = body['messages'][-1]['content']
    options = json.loads(content.split('Quote selection options:\n')[1].split('\nOriginal AnswerDraft:')[0])
    original = json.loads(content.split('\nOriginal AnswerDraft:\n')[1])
    choices = []
    for binding in options['references']:
        ci, ri = binding['claim_ordinal'], binding['citation_ordinal']
        try:
            ref = proposed['claims'][ci]['citations'][ri]
            quote = ref['quote']
            if quote.startswith('@quote:'):
                choices.append(quote)
                continue
            source_id = next((sid for sid in binding['sources']
                              if options['sources'][sid]['text'] == quote), None)
            if source_id is None and locate_span(passages[ref['passage']].chunk.text, quote):
                source_id = next((sid for sid in binding['sources']
                                  if (options['sources'][sid]['text'] in quote
                                      or quote in options['sources'][sid]['text'])), None)
            choices.append(binding['prefix'] + source_id if source_id else quote)
        except (IndexError, KeyError):
            choices.append('@quote:invalid-structure')
    result = {'choices': choices}
    audit = {'raw_citations': [
        {'valid': True, 'claim_ordinal': ci, 'citation_ordinal': ri, 'quote': ref['quote']}
        for ci, claim in enumerate(original['claims']) for ri, ref in enumerate(claim['citations'])
        if not any(b['claim_ordinal'] == ci and b['citation_ordinal'] == ri for b in options['references'])
    ]}
    if not QAService._quote_only(AnswerDraft.model_validate(original),
                                 AnswerDraft.model_validate(proposed), audit):
        # Send valid choices plus the prohibited structural rewrite; never count a
        # missing choices field as evidence that the structure guard works.
        result['prohibited_draft'] = proposed
    if 'missing_evidence' not in proposed:
        result['prohibited_draft'] = proposed
    return result


def setup(replay, outputs=None):
    repo, scope, passages, data = replay
    first = copy.deepcopy(data['draft'])
    second = copy.deepcopy(first)
    # Explicit continuous substrings retain the original PDF hyphens and line breaks.
    for ci, ri, start, stop in [
        (0, 1, 'a Frequency-aware', 'filtering out task-irrelevant artifacts'),
        (3, 0, 'EviDep leverages', 'and noisy segments during Bayesian fusion'),
        (4, 0, 'By directly infer-', 'severity score, in a unified, end-to-end manner'),
    ]:
        ref = second['claims'][ci]['citations'][ri]
        text = passages[ref['passage']].chunk.text
        ref['quote'] = text[text.index(start):text.index(stop) + len(stop)]
    scripted = outputs(first, second) if outputs else [first, second]
    calls = []

    def respond(request):
        calls.append(json.loads(request.content))
        assert len(calls) <= len(scripted), 'unexpected extra provider call'
        raw = scripted[len(calls) - 1]
        if isinstance(raw, BaseException):
            raise raw
        if isinstance(raw, int):
            return httpx.Response(raw, json={'error': {'message': 'offline failure'}})
        if raw == data['draft']:
            return httpx.Response(200, json=data['response'])  # Unmodified actual provider envelope.
        if isinstance(raw, dict) and 'Quote selection options:\n' in calls[-1]['messages'][-1]['content']:
            raw = choice_response(calls[-1], first, raw, passages)
        return httpx.Response(200, json={
            'choices': [{'finish_reason': 'length' if raw == 'truncated' else 'stop',
                         'message': {'content': '{' if raw == 'truncated' else json.dumps(raw)}}],
            'usage': {'prompt_tokens': 20, 'completion_tokens': 20},
        })

    model = OpenAICompatibleResearchModel('https://offline.invalid', 'fixture', None,
                                          transport=httpx.MockTransport(respond), max_output_tokens=2048)
    return QAService(repo, Index(passages), model), calls, first, second


async def run(replay, service, ctx=None):
    repo, scope, _, data = replay
    ctx = ctx or fakes.job_context()
    repo.save_job(ResearchJobRead(id=ctx.job_id, kind=JobKind.QA, state=JobState.RUNNING),
                  input_payload={})
    answer = await service.answer_with_correction(data['question'], scope, ctx, correct_partial=True)
    repo.save_answer(ctx.job_id, answer)
    assert ResearchRepository(repo.path).answers_for_job(ctx.job_id) == [answer]
    assert all(validate_citation(c, scope, repo)[0] for c in answer.citations)
    return answer, ctx, repo.qa_audits(job_id=ctx.job_id, question_id=answer.question_id)


@pytest.mark.asyncio
async def test_actual_c33_quote_only_recovery(replay):
    service, calls, first, second = setup(replay)
    audit = audit_draft(AnswerDraft.model_validate(first), replay[2], replay[1], replay[0],
                        complete_references=True)
    assert (audit['raw_claims'], audit['raw_citation_count'], audit['kept_claims'],
            audit['kept_citations']) == (5, 7, 2, 3)
    answer, ctx, records = await run(replay, service)
    assert answer.status == 'ANSWERED' and answer.failure is None
    assert [c.text for c in answer.claims] == [c['text'] for c in first['claims']]
    assert len(answer.citations) == 7
    assert len(calls) == ctx.ledger.usage.model_calls == ctx.ledger.usage.http_requests == 2
    assert ctx.ledger.usage.corrections == ctx.ledger.usage.output_recoveries == 0
    assert len(service.index.queries) == 1
    assert len(records) == 2 and records[0]['raw_response'] == first
    assert set(records[1]['raw_response']) == {'choices'} and records[1]['kind'] == 'quote_repair'
    assert records[1]['parent_attempt_id'] == records[0]['attempt_id']
    assert records[1]['generation_id'] != records[0]['generation_id']
    assert records[1]['parent_generation_id'] == records[0]['generation_id']
    assert records[-1]['retained_claims'] == 5
    assert records[-1]['retained_attempt_id'] == records[-1]['attempt_id']
    assert ctx.ledger.usage.input_tokens == sum(r['usage']['input_tokens'] for r in records)
    assert ctx.ledger.usage.output_tokens == sum(r['usage']['output_tokens'] for r in records)
    if os.environ.get('C34_EVIDENCE_DIR'):
        (Path(os.environ['C34_EVIDENCE_DIR']) / 'replay-witness.json').write_text(json.dumps({
            'scripted_repair_not_real_model_acceptance': True,
            'answer': answer.model_dump(mode='json'), 'audits': records,
            'usage': ctx.ledger.snapshot().model_dump(mode='json'), 'requests': calls,
        }, ensure_ascii=False, indent=2) + '\n')


@pytest.mark.asyncio
@pytest.mark.parametrize('change', ['text', 'kind', 'order', 'claims', 'refs', 'passage',
                                    'missing', 'omit_missing', 'valid_quote', 'fake', 'still_bad'])
async def test_repair_rejects_structure_and_invalid_quotes(replay, change):
    def outputs(first, second):
        claim = second['claims'][0]
        if change == 'text':
            claim['text'] += ' changed'
        elif change == 'kind':
            claim['kind'] = 'SYSTEM_INFERENCE'
        elif change == 'order':
            second['claims'].reverse()
        elif change == 'claims':
            second['claims'].pop()
        elif change == 'refs':
            claim['citations'].pop()
        elif change == 'passage':
            claim['citations'][1]['passage'] = 4
        elif change == 'missing':
            second['missing_evidence'] = ['new gap']
        elif change == 'omit_missing':
            second.pop('missing_evidence')
        elif change == 'valid_quote':
            claim['citations'][0]['quote'] = replay[2][4].chunk.text[:80]
        elif change == 'fake':
            claim['citations'][1]['quote'] = 'An invented source quotation.'
        else:
            return [first, first]
        return [first, second]
    service, calls, first, _ = setup(replay, outputs)
    answer, ctx, records = await run(replay, service)
    assert len(answer.claims) == 2 and len(answer.citations) == 3
    assert answer.status == 'PARTIAL'
    assert answer.failure.code in {'CITATION_VALIDATION_FAILED', 'MODEL_OUTPUT_INVALID'}
    assert answer.completion['verification_errors'] and not answer.missing_evidence
    assert len(calls) == 2 and len(service.index.queries) == 1
    assert records[0]['raw_response'] == first and records[-1]['retained_claims'] == 2
    assert ctx.ledger.usage.corrections == 0


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['valid', 'bad_passage', 'owner', 'chunk', 'page', 'scope', 'no_refs'])
async def test_ineligible_or_valid_first_answer_stays_one_call(replay, mode):
    def outputs(first, second):
        if mode == 'valid':
            return [second]
        if mode == 'bad_passage':
            first['claims'][0]['citations'][1]['passage'] = 999
        elif mode == 'owner':
            replay[2][5].paper_id = uuid4()
        elif mode == 'chunk':
            replay[2][5].chunk = replay[2][5].chunk.model_copy(update={'text': 'changed source'})
        elif mode == 'page':
            p = replay[2][5]
            with replay[0].transaction() as conn:
                conn.execute('UPDATE document_pages SET normalized_text=? WHERE document_id=? AND page=?',
                             ('changed', str(p.document_id), p.chunk.page))
        elif mode == 'scope':
            replay[1].clear()
        elif mode == 'no_refs':
            first['claims'][1]['citations'] = []
        return [first]
    service, calls, _, _ = setup(replay, outputs)
    answer, _, _ = await run(replay, service)
    assert len(calls) == (0 if mode == 'scope' else 1)
    assert (answer.status == 'ANSWERED') == (mode == 'valid')


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', [
    'first_truncated', 'repair_truncated', 'provider', 'budget', 'cancel', 'task_cancel',
])
async def test_two_call_ceiling_and_safe_fallback(replay, mode):
    def outputs(first, second):
        return (['truncated', first] if mode == 'first_truncated' else
                [first, 'truncated' if mode == 'repair_truncated' else
                 asyncio.CancelledError() if mode == 'task_cancel' else 503])
    service, calls, first, _ = setup(replay, outputs)
    question_id = uuid4()
    original = service.answer

    async def identified(*args, **kwargs):
        kwargs['question_id'] = question_id
        return await original(*args, **kwargs)

    service.answer = identified
    ctx = (fakes.job_context(ledger=BudgetLedger(ResearchBudget(max_model_calls=1)))
           if mode == 'budget' else fakes.job_context())
    if mode == 'cancel':
        ctx.cancel_requested = lambda: bool(
            replay[0].qa_audits(job_id=ctx.job_id, question_id=question_id)
        )
    answer, ctx, records = await run(replay, service, ctx)
    assert len(answer.claims) == 2 and len(answer.citations) == 3
    assert answer.completion['verification_errors']
    assert len(calls) == ctx.ledger.usage.model_calls == (1 if mode in ('budget', 'cancel') else 2)
    assert ctx.ledger.usage.corrections == 0
    assert ctx.ledger.usage.output_recoveries == (1 if mode == 'first_truncated' else 0)
    assert answer.failure.category == ('BUDGET' if mode == 'budget' else
                                       'CANCELLED' if mode in ('cancel', 'task_cancel') else 'MODEL')
    assert records[-1]['retained_claims'] == 2
    if len(calls) == 2:
        assert calls[1]['max_tokens'] == calls[0]['max_tokens'] * (
            2 if mode == 'first_truncated' else 1
        )


@pytest.mark.asyncio
@pytest.mark.parametrize('long', [False, True])
@pytest.mark.parametrize('hyphen', ['-', '–'])
async def test_neutral_short_and_long_exact_repair(replay, long, hyphen):
    repo, scope, passages, data = replay
    p = passages[0]
    text = f'Cedar uses a wave{hyphen}\nlength sensor to measure signals. '
    if long:
        text += ''.join(f'Reading {i} records stable sensor measurements. ' for i in range(20))
    text = text.rstrip()  # C36 candidates require a non-whitespace paragraph boundary.
    first = {'claims': [{'text': 'Cedar measures signals.', 'kind': 'PAPER_FACT',
                         'citations': [{'passage': 0, 'quote': text.replace(hyphen + '\n', hyphen)}]}],
             'missing_evidence': []}
    second = copy.deepcopy(first)
    second['claims'][0]['citations'][0]['quote'] = text
    service, calls, _, _ = setup(replay, lambda a, b: [first, second])
    with repo.transaction() as conn:
        conn.execute('UPDATE document_pages SET normalized_text=? WHERE document_id=? AND page=?',
                     (text, str(p.document_id), p.chunk.page))
        conn.execute('UPDATE chunks SET text=?,span_start=0,span_end=? WHERE id=?',
                     (text, len(text), p.chunk.id))
    p.chunk = repo.chunk(p.chunk.id)
    answer, ctx, _ = await run(replay, service)
    assert answer.status == 'ANSWERED' and len(answer.claims) == 1
    assert all(c.quoted_span in text and len(c.quoted_span) <= 600 for c in answer.citations)
    assert len(calls) == ctx.ledger.usage.model_calls == 2


@pytest.mark.parametrize('failure', [None, 'provider', 'quote', 'budget'])
def test_api_terminal_persistence_and_ledger(replay, tmp_path, failure):
    from uuid import UUID

    from tests.research.test_research_api import build_client, wait_for

    def outputs(first, second):
        return [first, 503 if failure == 'provider' else first if failure == 'quote' else second]
    service, calls, first, _ = setup(replay, outputs)
    repo, scope, _, data = replay
    client, research = build_client(tmp_path, model=service.model)
    research['index'].retrieve = service.index.retrieve
    research['index'].expand_context = service.index.expand_context
    with client:
        conv = client.post('/api/v1/research/conversations', json={
            'scope': [s.model_dump(mode='json') for s in scope],
        }).json()
        body = {'question': data['question']}
        if failure == 'budget':
            research['jobs'].default_budget = ResearchBudget(max_model_calls=1)
        response = client.post(f"/api/v1/research/conversations/{conv['id']}/questions", json=body)
        assert response.status_code == 200
        job = wait_for(client, response.json()['job']['id'])
        assert job['state'] == ('BUDGET_EXHAUSTED' if failure == 'budget' else
                                'FAILED' if failure else 'COMPLETED')
        result = client.get(f"/api/v1/research/jobs/{job['id']}/result").json()['result']
        assert len(result['claims']) == (2 if failure else 5)
        stored = ResearchRepository(repo.path).answers_for_job(UUID(job['id']))[0]
        assert stored.model_dump(mode='json') == result
        records = repo.qa_audits(job_id=job['id'], question_id=result['question_id'])
        assert records[0]['raw_response'] == first and len(records) == 2
        assert records[-1]['retained_claims'] == len(result['claims'])
        assert job['usage']['model_calls'] == len(calls) == (1 if failure == 'budget' else 2)
        assert job['usage']['http_requests'] == len(calls)


@pytest.mark.asyncio
async def test_deadline_before_repair_keeps_first_answer(replay):
    service, calls, _, _ = setup(replay)
    ctx = fakes.job_context()
    save = replay[0].save_qa_audit

    def expire_after_draft(record):
        save(record)
        if record.get('raw_response'):
            ctx.deadline = ctx.ledger.now() - 1

    replay[0].save_qa_audit = expire_after_draft
    answer, _, records = await run(replay, service, ctx)
    assert len(calls) == 1 and len(answer.claims) == 2 and len(answer.citations) == 3
    assert answer.failure.code == 'BUDGET_EXHAUSTED:TIME'
    assert answer.completion['verification_errors']
    assert records[-1]['kind'] == 'quote_repair' and not records[-1]['model_called']
    assert records[-1]['retained_attempt_id'] == records[0]['attempt_id']


@pytest.mark.asyncio
async def test_quote_recovery_preserves_real_gap_without_third_call_or_search(replay):
    def outputs(first, second):
        first['missing_evidence'] = second['missing_evidence'] = ['An explicitly unreported detail']
        return [first, second]
    service, calls, _, _ = setup(replay, outputs)
    answer, ctx, _ = await run(replay, service)
    assert answer.status == 'PARTIAL' and answer.failure is None
    assert len(answer.claims) == 5 and answer.missing_evidence == ['An explicitly unreported detail']
    assert len(calls) == ctx.ledger.usage.model_calls == 2
    assert len(service.index.queries) == 1 and ctx.ledger.usage.corrections == 0
