"""C35 actual envelopes and scripted source selection through the real decoder."""
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from paper_search.research.budget import BudgetLedger
from paper_search.research.models import ResearchBudget
from paper_search.research.providers import OpenAICompatibleResearchModel
from paper_search.research.qa import AnswerDraft, QAService
from tests.research import fakes
from tests.research.replay import load_replay
from tests.research.test_c34_qa_quote_recovery import Index, choice_response, run
from tests.research.test_c34_qa_quote_recovery import replay as replay  # noqa: F401
from tests.research.test_c34_qa_quote_recovery import setup as exact_setup

RESPONSES = load_replay(Path(__file__).parent / 'fixtures/c35-qa-responses.json')['responses']


def draft(response):
    return json.loads(response['choices'][0]['message']['content'])


def selected(request):
    content = request['messages'][-1]['content']
    result = draft(RESPONSES[0])
    needles = {(0, 1): 'a Frequency-aware', (3, 0): 'EviDep leverages', (4, 0): 'By directly infer-'}
    if 'Quote selection options:\n' not in content:
        for ci, ri in needles:
            result['claims'][ci]['citations'][ri]['quote'] = '@quote:unavailable-source-selection'
        return result, {}
    options = json.loads(content.split('Quote selection options:\n')[1].split('\nOriginal AnswerDraft:')[0])
    for ref in options['references']:
        ci, ri = ref['claim_ordinal'], ref['citation_ordinal']
        source = next(s for s in ref['sources'] if needles[ci, ri] in options['sources'][s]['text'])
        result['claims'][ci]['citations'][ri]['quote'] = ref['prefix'] + source
    return result, options


def setup(replay, change=None, actual=False, first=None, selector=selected):
    calls, selections = [], []

    def respond(request):
        body = json.loads(request.content)
        calls.append(body)
        assert len(calls) <= 2
        if len(calls) == 1 or actual:
            response = copy.deepcopy(RESPONSES[len(calls) - 1])
            if first is not None:
                response['choices'][0]['message']['content'] = json.dumps(first)
        else:
            result, options = selector(body)
            if change:
                change(result, options)
            selections.append((copy.deepcopy(result), options))
            response = copy.deepcopy(RESPONSES[1])
            result = choice_response(body, first or draft(RESPONSES[0]), result, replay[2])
            response['choices'][0]['message']['content'] = json.dumps(result)
        return httpx.Response(200, json=response)

    model = OpenAICompatibleResearchModel('https://offline.invalid', 'fixture', None,
                                          transport=httpx.MockTransport(respond), max_output_tokens=2048)
    return QAService(replay[0], Index(replay[2]), model), calls, selections


@pytest.mark.asyncio
async def test_actual_c35_unchanged_responses_still_fail(replay):
    service, calls, _ = setup(replay, actual=True)
    answer, _, records = await run(replay, service)
    assert RESPONSES[0]['id'] != RESPONSES[1]['id']
    assert draft(RESPONSES[0]) == draft(RESPONSES[1])
    assert len(answer.claims) == 2 and len(answer.citations) == 3
    assert answer.failure is not None
    assert [r['response'] for r in records] == RESPONSES
    assert len(calls) == 2 and len(service.index.queries) == 1
    if os.environ.get('C36_EVIDENCE_DIR'):
        (Path(os.environ['C36_EVIDENCE_DIR']) / 'before/c35-replay.json').write_text(json.dumps({
            'unmodified_actual_C35_envelopes': True, 'source_fixture': 'c34-qa-replay.json',
            'answer': answer.model_dump(mode='json'), 'audits': records,
        }, ensure_ascii=False, indent=2) + '\n')


@pytest.mark.asyncio
async def test_c35_selection_full_transport_decode(replay):
    service, calls, selections = setup(replay)
    answer, ctx, records = await run(replay, service)
    assert answer.failure is None and answer.status == 'ANSWERED'
    assert len(answer.claims) == 5 and len(answer.citations) == 7
    assert [c.text for c in answer.claims] == [c['text'] for c in draft(RESPONSES[0])['claims']]
    assert len(calls) == ctx.ledger.usage.model_calls == 2
    assert any('source-selection marker' in m['content'] for m in calls[1]['messages']
               if m['role'] == 'system')
    assert len(service.index.queries) == 1 and ctx.ledger.usage.corrections == 0
    assert ctx.ledger.usage.output_recoveries == 0
    assert records[0]['response'] == RESPONSES[0]
    assert set(records[1]['raw_response']) == {'choices'}
    resolution = records[1]['quote_selection']
    assert resolution['accepted'] and len(resolution['resolved']) == 3
    assert resolution['semantic_support_verified'] is False
    assert resolution['strict_audit_input'] == 'program_resolved_draft_not_provider_output'
    assert resolution['strict_audit']['kept_claims'] == 5
    assert resolution['strict_audit']['kept_citations'] == 7
    for item in resolution['resolved']:
        p = replay[2][item['passage']]
        assert item['text'] == p.chunk.text[item['span_start'] - p.chunk.span_start:
                                           item['span_end'] - p.chunk.span_start]
        assert item['marker'] != item['text']
    assert records[1]['retained_claims'] == 5 and records[1]['retained_citations'] == 7
    if os.environ.get('C36_EVIDENCE_DIR'):
        (Path(os.environ['C36_EVIDENCE_DIR']) / 'decode-witness.json').write_text(json.dumps({
            'scripted_selection_not_real_model_acceptance': True,
            'audits': records, 'answer': answer.model_dump(mode='json'), 'requests': calls,
            'usage': ctx.ledger.snapshot().model_dump(mode='json'),
        }, ensure_ascii=False, indent=2) + '\n')


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', [
    'unknown', 'cross_passage', 'wrong_source', 'old_generation', 'out_of_range', 'missing_ref', 'extra_ref',
    'missing_claim', 'extra_claim',
    'text', 'kind', 'order', 'missing_evidence', 'omit_missing', 'valid_quote', 'fake', 'unchanged',
    'source_chunk', 'source_page',
])
async def test_selection_rejects_invalid_binding_or_changed_answer(replay, mode):
    def change(result, options):
        claim = result['claims'][0]
        ref = claim['citations'][1]
        if mode == 'unknown':
            ref['quote'] = '@quote:unknown'
        elif mode == 'cross_passage':
            ref['quote'] = result['claims'][3]['citations'][0]['quote']
        elif mode == 'wrong_source':
            ref['quote'] = options['references'][0]['prefix'] + options['references'][1]['sources'][0]
        elif mode == 'old_generation':
            ref['quote'] = ref['quote'].replace(ref['quote'].split(':')[1], 'old-generation')
        elif mode == 'out_of_range':
            ref['quote'] = options['references'][0]['prefix'] + 'p5s999'
        elif mode == 'missing_ref':
            claim['citations'].pop()
        elif mode == 'extra_ref':
            claim['citations'].append(copy.deepcopy(ref))
        elif mode == 'missing_claim':
            result['claims'].pop()
        elif mode == 'extra_claim':
            result['claims'].append(copy.deepcopy(claim))
        elif mode == 'text':
            claim['text'] += ' Changed assertion'
        elif mode == 'kind':
            claim['kind'] = 'SYSTEM_INFERENCE'
        elif mode == 'order':
            result['claims'].reverse()
        elif mode == 'missing_evidence':
            result['missing_evidence'] = ['new gap']
        elif mode == 'omit_missing':
            result.pop('missing_evidence')
        elif mode == 'valid_quote':
            claim['citations'][0]['quote'] = replay[2][4].chunk.text[:80]
        elif mode == 'fake':
            ref['quote'] = 'Fabricated evidence that never occurred.'
        elif mode == 'unchanged':
            ref['quote'] = draft(RESPONSES[0])['claims'][0]['citations'][1]['quote']
        elif mode == 'source_chunk':
            replay[2][5].chunk = replay[2][5].chunk.model_copy(update={'text': 'Forged source'})
        elif mode == 'source_page':
            p = replay[2][5]
            with replay[0].transaction() as conn:
                conn.execute('UPDATE document_pages SET normalized_text=? WHERE document_id=? AND page=?',
                             ('Forged source', str(p.document_id), p.chunk.page))
    service, calls, _ = setup(replay, change)
    answer, _, records = await run(replay, service)
    assert len(answer.claims) == (1 if mode == 'source_page' else 2)
    assert len(answer.citations) == (1 if mode == 'source_page' else 3)
    assert answer.failure is not None
    assert not records[1].get('quote_selection', {}).get('accepted', False)
    assert len(calls) == 2 and len(service.index.queries) == 1
    assert records[0]['response'] == RESPONSES[0]


def options_from(request):
    content = request['messages'][-1]['content']
    return json.loads(content.split('Quote selection options:\n')[1].split('\nOriginal AnswerDraft:')[0])


def first_options(request):
    options = options_from(request)
    result = json.loads(request['messages'][-1]['content'].split('\nOriginal AnswerDraft:\n')[1])
    for binding in options['references']:
        ref = result['claims'][binding['claim_ordinal']]['citations'][binding['citation_ordinal']]
        ref['quote'] = binding['prefix'] + binding['sources'][0]
    return result, options


@pytest.mark.asyncio
@pytest.mark.parametrize('long', [False, True])
@pytest.mark.parametrize('hyphen', ['-', '–'])
async def test_neutral_bounded_selection_preserves_literal_source(replay, long, hyphen):
    repo, _, passages, _ = replay
    p = passages[0]
    text = f'Cedar uses a wave{hyphen}\nlength sensor to measure signals'
    if long:
        text += ' and records stable sensor measurements' * 35
    text += '.\n\nA different paragraph describes other equipment.'
    with repo.transaction() as conn:
        conn.execute('UPDATE document_pages SET normalized_text=? WHERE document_id=? AND page=?',
                     (text, str(p.document_id), p.chunk.page))
        conn.execute('UPDATE chunks SET text=?,span_start=0,span_end=? WHERE id=?',
                     (text, len(text), p.chunk.id))
    p.chunk = repo.chunk(p.chunk.id)
    first = {'claims': [{'text': 'Cedar measures signals.', 'kind': 'PAPER_FACT',
                         'citations': [{'passage': 0, 'quote': 'This is an invalid quotation.'}]}],
             'missing_evidence': []}
    service, calls, selections = setup(replay, first=first, selector=first_options)
    answer, _, records = await run(replay, service)
    assert answer.failure is None and len(answer.claims) == len(answer.citations) == 1
    quote = answer.citations[0].quoted_span
    assert hyphen + '\n' in quote and quote in text and len(quote) <= 600
    assert '\n\n' not in quote and quote != text
    assert len(calls) == 2 and records[-1]['quote_selection']['accepted']
    sources = selections[0][1]['sources']
    assert len(sources) <= 24 and all(len(s['text']) <= 600 for s in sources.values())


@pytest.mark.asyncio
@pytest.mark.parametrize('swap', [False, True])
async def test_same_passage_separate_ref_bindings_and_source_deduplication(replay, swap):
    first = {'claims': [{'text': 'A source selection test.', 'kind': 'PAPER_FACT',
                         'citations': [{'passage': 0, 'quote': 'Invalid quotation one.'},
                                       {'passage': 0, 'quote': 'Invalid quotation two.'}]}],
             'missing_evidence': []}

    def change(result, options):
        assert len({s['passage'] for s in options['sources'].values()}) == 1
        assert options['references'][0]['sources'] == options['references'][1]['sources']
        if swap:
            result['claims'][0]['citations'][1]['quote'] = result['claims'][0]['citations'][0]['quote']
    service, _, _ = setup(replay, change, first=first, selector=first_options)
    answer, _, records = await run(replay, service)
    assert (answer.failure is None) == (not swap)
    assert len(answer.claims) == (0 if swap else 1)
    assert records[-1]['quote_selection']['accepted'] == (not swap)


@pytest.mark.parametrize('text', [
    'A repeated source sentence. A repeated source sentence.',
    'A repeated source sentence.\n\nA repeated source sentence.',
    'A repeated source sentence. A repeated\nsource sentence.',
])
def test_duplicate_or_whitespace_ambiguous_locations_not_offered(replay, text):
    replay[2][0].chunk = replay[2][0].chunk.model_copy(update={'text': text})
    options = QAService._quote_options(
        SimpleNamespace(passages=replay[2]),
        {'raw_citations': [{'valid': False, 'passage': 0, 'claim_ordinal': 0, 'citation_ordinal': 0}]},
        'current-generation',
    )
    assert not options['sources'] and not options['references'][0]['sources']


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['budget', 'cancel'])
async def test_selection_budget_cancel_preserve_first_safe_answer(replay, mode):
    service, calls, _ = setup(replay)
    ctx = fakes.job_context(ledger=BudgetLedger(ResearchBudget(max_model_calls=1)))
    if mode == 'cancel':
        ctx = fakes.job_context()
        saved = []
        save = replay[0].save_qa_audit

        def capture(record):
            save(record)
            saved.append(record)

        replay[0].save_qa_audit = capture
        ctx.cancel_requested = lambda: bool(saved)
    answer, _, records = await run(replay, service, ctx)
    assert len(answer.claims) == 2 and len(answer.citations) == 3
    assert answer.failure.category == ('BUDGET' if mode == 'budget' else 'CANCELLED')
    assert len(calls) == 1 and len(service.index.queries) == 1
    assert records[-1]['retained_attempt_id'] == records[0]['attempt_id']


def test_unknown_selection_is_not_treated_as_verbatim_quote(replay):
    original = AnswerDraft.model_validate(draft(RESPONSES[0]))
    original.claims[0].citations[1].quote = '@quote:unknown'
    resolved, audit = QAService._resolve_quotes(original, None, {'sources': {}, 'references': []})
    assert not audit[0]['valid'] and resolved == original


@pytest.mark.parametrize('field', [
    'chunk_id', 'document_id', 'index_id', 'paper_id', 'page', 'span_start', 'text',
])
def test_resolution_rechecks_source_identity_and_offset(replay, field):
    retrieval = SimpleNamespace(passages=replay[2])
    options = QAService._quote_options(retrieval, {'raw_citations': [{
        'valid': False, 'passage': 5, 'claim_ordinal': 0, 'citation_ordinal': 1,
        'reason': 'QUOTE_NOT_IN_SPAN', 'quote': draft(RESPONSES[0])['claims'][0]['citations'][1]['quote'],
    }]}, 'current-generation')
    binding = options['references'][0]
    source_id = binding['sources'][0]
    original = AnswerDraft.model_validate(draft(RESPONSES[0]))
    original.claims[0].citations[1].quote = binding['prefix'] + source_id
    source = options['sources'][source_id]
    source[field] = source[field] + 1 if isinstance(source[field], int) else 'forged'
    resolved, mappings = QAService._resolve_quotes(original, retrieval, options)
    assert not mappings[0]['valid'] and resolved == original


@pytest.mark.asyncio
@pytest.mark.parametrize('truncated', ['initial', 'supplement'])
async def test_two_chat_ceiling_includes_semantic_supplement_truncation(replay, truncated):
    def outputs(first, second):
        second['missing_evidence'] = ['An unreported calibration detail']
        return ['truncated', second] if truncated == 'initial' else [second, 'truncated']
    service, calls, _, second = exact_setup(replay, outputs)
    answer, ctx, _ = await run(replay, service)
    assert len(calls) == ctx.ledger.usage.model_calls == 2
    assert len(service.index.queries) == (1 if truncated == 'initial' else 2)
    assert ctx.ledger.usage.output_recoveries == (1 if truncated == 'initial' else 0)
    assert len(answer.claims) == 5 and len(answer.citations) == 7
    assert [c.text for c in answer.claims] == [c['text'] for c in second['claims']]
    assert answer.status == 'PARTIAL' and answer.missing_evidence
    if truncated == 'supplement':
        assert answer.failure.code == 'MODEL_OUTPUT_TRUNCATED'
