"""C39 public first response with current-nonce choices, entirely offline."""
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

RESPONSE = load_replay(Path(__file__).parent / 'fixtures/c39-qa-response.json')


@pytest.mark.asyncio
@pytest.mark.parametrize('target', ['p4s3', 'p4s1'])
async def test_c39_short_quote_binding(replay, target):
    calls = []
    original = json.loads(RESPONSE['choices'][0]['message']['content'])

    def respond(request):
        body = json.loads(request.content)
        calls.append(body)
        assert len(calls) <= 2
        response = copy.deepcopy(RESPONSE)
        if len(calls) == 2:
            options = options_from(body)
            assert [(r['claim_ordinal'], r['citation_ordinal']) for r in options['references']] == [
                (0, 1), (1, 3)]
            assert 'CMD' in options['sources']['p4s1']['text']
            assert 'CMD' not in options['sources']['p4s3']['text']
            # Preserve C39's wrong target, rebinding both markers to THIS request.
            choices = [r['prefix'] + sid for r, sid in zip(
                options['references'], ['p5s1', target], strict=True)]
            response['choices'][0]['message']['content'] = json.dumps({'choices': choices})
        return httpx.Response(200, json=response)

    model = OpenAICompatibleResearchModel('https://offline.invalid', 'fixture', None,
                                          transport=httpx.MockTransport(respond), max_output_tokens=2048)
    service = QAService(replay[0], Index(replay[2]), model)
    answer, ctx, records = await run(replay, service)
    assert records[0]['response'] == RESPONSE and records[0]['raw_response'] == original
    assert len(calls) == ctx.ledger.usage.model_calls == ctx.ledger.usage.http_requests == 2
    assert len(service.index.queries) == 1 and ctx.ledger.usage.corrections == 0
    selection = records[1]['quote_selection']
    raw_choices = records[1]['raw_response']['choices']
    assert all(choice.startswith(binding['prefix']) for choice, binding in zip(
        raw_choices, selection['options']['references'], strict=True))
    if os.environ.get('C40_EVIDENCE_DIR'):
        (Path(os.environ['C40_EVIDENCE_DIR']) / f'{target}-witness.json').write_text(json.dumps({
            'offline_scripted_choices': True, 'audits': records,
            'answer': answer.model_dump(mode='json'),
            'usage': ctx.ledger.snapshot().model_dump(mode='json'),
        }, ensure_ascii=False, indent=2) + '\n')
    if target == 'p4s3':
        assert selection['accepted'] is False
        assert 'p4s3' not in selection['options']['references'][1]['sources']
        assert answer.status == 'PARTIAL' and answer.failure is not None
        assert len(answer.claims) == 2 and len(answer.citations) == 5
        assert records[1]['retained_attempt_id'] == records[0]['attempt_id']
        assert [c.text for c in answer.claims] == [original['claims'][i]['text'] for i in (2, 3)]
    else:
        assert selection['accepted'] is True
        assert answer.status == 'ANSWERED' and answer.failure is None
        assert len(answer.claims) == 4 and len(answer.citations) == 13
        rebuilt = copy.deepcopy(selection['reconstructed_draft'])
        changed = [(ci, ri) for ci, claim in enumerate(original['claims'])
                   for ri, ref in enumerate(claim['citations'])
                   if rebuilt['claims'][ci]['citations'][ri] != ref]
        assert changed == [(0, 1), (1, 3)]
        for (ci, ri), sid in zip(changed, ['p5s1', 'p4s1'], strict=True):
            assert (rebuilt['claims'][ci]['citations'][ri]['quote']
                    == selection['options']['sources'][sid]['text'])
            rebuilt['claims'][ci]['citations'][ri]['quote'] = original['claims'][ci]['citations'][ri]['quote']
        assert rebuilt == original
        assert selection['strict_audit']['kept_citations'] == 13
