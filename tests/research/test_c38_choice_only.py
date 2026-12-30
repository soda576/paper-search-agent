"""Offline C37 envelopes through the actual provider decoder; no live acceptance."""
import copy
import json
import os
from pathlib import Path

import httpx
import pytest

from paper_search.research.providers import OpenAICompatibleResearchModel
from paper_search.research.qa import QAService
from tests.research.replay import load_replay
from tests.research.test_c34_qa_quote_recovery import Index, run
from tests.research.test_c34_qa_quote_recovery import replay as replay  # noqa: F401
from tests.research.test_c36_quote_selection import options_from

RESPONSES = load_replay(Path(__file__).parent / 'fixtures/c37-qa-responses.json')['responses']


def setup(replay, mode, omit_missing=False):
    calls = []

    def respond(request):
        body = json.loads(request.content)
        calls.append(body)
        response = copy.deepcopy(RESPONSES[min(len(calls) - 1, 1)])
        assert len(calls) <= 2
        if len(calls) == 1 and omit_missing:
            initial = json.loads(response['choices'][0]['message']['content'])
            initial.pop('missing_evidence')
            response['choices'][0]['message']['content'] = json.dumps(initial)
        if len(calls) == 2 and mode != 'actual':
            options = options_from(body)
            needles = ['a Frequency-aware', 'EviDep leverages']
            choices = [r['prefix'] + next(s for s in r['sources'] if needle in options['sources'][s]['text'])
                       for r, needle in zip(options['references'], needles, strict=True)]
            result = {'choices': choices}
            if mode == 'missing':
                choices.pop(0)  # C37 chose only c3r0p2 and omitted c0r1p5.
            elif mode == 'swap':
                choices.reverse()
            elif mode == 'duplicate':
                choices[1] = choices[0]
            elif mode == 'old':
                choices[0] = choices[0].replace(choices[0].split(':')[1], 'old-generation')
            elif mode == 'unknown':
                choices[0] += 'unknown'
            elif mode == 'extra':
                result['claims'] = []
            elif mode == 'null':
                result['choices'] = None
            elif mode == 'empty':
                result = {}
            elif mode == 'blank':
                choices[0] = ''
            elif mode == 'zero':
                result['choices'] = []
            elif mode == 'long':
                choices.append(choices[0])
            response['choices'][0]['message']['content'] = json.dumps(result)
        return httpx.Response(200, json=response)

    model = OpenAICompatibleResearchModel('https://offline.invalid', 'fixture', None,
                                          transport=httpx.MockTransport(respond), max_output_tokens=2048)
    return QAService(replay[0], Index(replay[2]), model), calls


@pytest.mark.asyncio
async def test_c37_complete_choices_reconstruct_all_original_refs(replay):
    service, calls = setup(replay, 'complete')
    answer, ctx, records = await run(replay, service)
    original = json.loads(RESPONSES[0]['choices'][0]['message']['content'])
    assert answer.failure is None
    assert len(answer.claims) == 4 and len(answer.citations) == 6
    assert [c.text for c in answer.claims] == [c['text'] for c in original['claims']]
    assert records[0]['response'] == RESPONSES[0]
    assert set(records[1]['raw_response']) == {'choices'}
    raw = records[1]['raw_response']
    assert len(json.dumps(raw)) < len(json.dumps(original)) // 3
    assert all(c['text'] not in json.dumps(raw) for c in original['claims'])
    rebuilt = records[1]['quote_selection']['reconstructed_draft']
    assert rebuilt['missing_evidence'] == original['missing_evidence']
    assert [c['kind'] for c in rebuilt['claims']] == [c['kind'] for c in original['claims']]
    for ci, claim in enumerate(original['claims']):
        assert ([r['passage'] for r in rebuilt['claims'][ci]['citations']]
                == [r['passage'] for r in claim['citations']])
        for ri, ref in enumerate(claim['citations']):
            if (ci, ri) not in {(0, 1), (3, 0)}:
                assert rebuilt['claims'][ci]['citations'][ri] == ref
    assert records[1]['quote_selection']['strict_audit']['kept_citations'] == 6
    assert records[1]['quote_selection']['semantic_support_verified'] is False
    assert len(calls) == ctx.ledger.usage.model_calls == 2
    assert len(service.index.queries) == 1 and ctx.ledger.usage.corrections == 0
    schema = json.loads(calls[1]['messages'][0]['content'].split('\n', 1)[1])
    assert set(schema['properties']) == {'choices'} and schema['additionalProperties'] is False
    if os.environ.get('C38_EVIDENCE_DIR'):
        (Path(os.environ['C38_EVIDENCE_DIR']) / 'decode-witness.json').write_text(json.dumps({
            'offline_scripted_choices_not_real_acceptance': True, 'requests': calls,
            'audits': records, 'answer': answer.model_dump(mode='json'),
            'usage': ctx.ledger.snapshot().model_dump(mode='json'),
        }, ensure_ascii=False, indent=2) + '\n')


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['actual', 'missing', 'swap', 'duplicate', 'old', 'unknown',
                                  'extra', 'null', 'empty', 'long', 'blank', 'zero'])
async def test_c37_incomplete_or_invalid_choices_keep_first_safe_answer(replay, mode):
    service, calls = setup(replay, mode)
    answer, _, records = await run(replay, service)
    assert len(answer.claims) == 2 and len(answer.citations) == 3
    assert answer.failure is not None
    assert len(calls) == 2 and len(service.index.queries) == 1
    assert records[-1]['retained_attempt_id'] == records[0]['attempt_id']
    if mode == 'actual':
        assert [r['response'] for r in records] == RESPONSES


@pytest.mark.asyncio
async def test_legal_first_draft_default_missing_evidence_is_preserved(replay):
    service, calls = setup(replay, 'complete', omit_missing=True)
    answer, _, records = await run(replay, service)
    assert answer.failure is None and len(answer.claims) == 4 and len(answer.citations) == 6
    assert not answer.missing_evidence and len(calls) == 2
    assert records[-1]['quote_selection']['reconstructed_draft']['missing_evidence'] == []


@pytest.mark.parametrize('change', ['text', 'kind', 'order', 'claim_count', 'reference_count',
                                   'passage', 'valid_quote', 'missing_evidence'])
def test_reconstruction_guard_rejects_structural_mutation(change):
    from paper_search.research.models import ClaimKind
    from paper_search.research.qa import AnswerDraft

    original = AnswerDraft.model_validate(json.loads(RESPONSES[0]['choices'][0]['message']['content']))
    changed = original.model_copy(deep=True)
    audit = {'raw_citations': [{'valid': True, 'claim_ordinal': 0, 'citation_ordinal': 0,
                               'quote': original.claims[0].citations[0].quote}]}
    if change == 'text':
        changed.claims[0].text += ' changed'
    elif change == 'kind':
        changed.claims[0].kind = ClaimKind.SYSTEM_INFERENCE
    elif change == 'order':
        changed.claims.reverse()
    elif change == 'claim_count':
        changed.claims.pop()
    elif change == 'reference_count':
        changed.claims[0].citations.pop()
    elif change == 'passage':
        changed.claims[0].citations[1].passage = 4
    elif change == 'valid_quote':
        changed.claims[0].citations[0].quote = 'changed valid quote'
    elif change == 'missing_evidence':
        changed.missing_evidence = ['changed gap']
    assert not QAService._quote_only(original, changed, audit)
