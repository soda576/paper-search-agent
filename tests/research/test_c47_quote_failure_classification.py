"""Quote recovery format failures through the real decoder, without network."""
import copy
import json
import os
from pathlib import Path

import httpx
import pytest

from paper_search.research.budget import BudgetExhausted, JobCancelled
from paper_search.research.providers import OpenAICompatibleResearchModel, ProviderUnavailable
from paper_search.research.qa import QAService
from tests.research.test_c34_qa_quote_recovery import Index, run
from tests.research.test_c34_qa_quote_recovery import replay as replay  # noqa: F401
from tests.research.test_c38_choice_only import RESPONSES


@pytest.mark.asyncio
@pytest.mark.parametrize('mode,provider_code,format_error', [
    ('invalid', 'MODEL_OUTPUT_INVALID', True),
    ('not_json', 'MODEL_OUTPUT_NOT_JSON', True),
    ('empty', 'MODEL_OUTPUT_EMPTY', True),
    ('truncated', 'MODEL_OUTPUT_TRUNCATED', True),
    ('http', 'MODEL_HTTP_ERROR', False),
    ('network', 'MODEL_REQUEST_FAILED', False),
    ('unavailable', 'CHAT_MODEL_NOT_CONFIGURED', False),
    ('budget', 'BUDGET_EXHAUSTED:MODEL', False),
    ('cancel', 'CANCELLED', False),
])
async def test_quote_repair_preserves_safe_answer_and_original_failure(
    replay, mode, provider_code, format_error,
):
    calls, envelopes = [], []

    def respond(request):
        calls.append(json.loads(request.content))
        assert len(calls) <= 2
        response = copy.deepcopy(RESPONSES[0])
        initial = json.loads(response['choices'][0]['message']['content'])
        initial['missing_evidence'] = ['Unreported calibration detail']
        response['choices'][0]['message']['content'] = json.dumps(initial)
        if len(calls) == 2:
            if mode == 'unavailable':
                raise ProviderUnavailable('CHAT_MODEL_NOT_CONFIGURED')
            if mode == 'budget':
                raise BudgetExhausted('MODEL')
            if mode == 'cancel':
                raise JobCancelled()
            if mode == 'network':
                raise httpx.ConnectError('offline controlled failure', request=request)
            if mode == 'http':
                response = {'error': {'message': 'offline HTTP failure'}}
            else:
                response['choices'][0]['message']['content'] = {
                    'invalid': '{"choices":null}', 'not_json': '{', 'empty': None,
                    'truncated': '{',
                }[mode]
                response['choices'][0]['finish_reason'] = 'length' if mode == 'truncated' else 'stop'
        envelopes.append(response)
        return httpx.Response(503 if mode == 'http' and len(calls) == 2 else 200, json=response)

    model = OpenAICompatibleResearchModel('https://offline.invalid', 'fixture', None,
                                          transport=httpx.MockTransport(respond), max_output_tokens=2048)
    service = QAService(replay[0], Index(replay[2]), model)
    answer, ctx, records = await run(replay, service)
    assert len(answer.claims) == 2 and len(answer.citations) == 3
    assert answer.status == 'PARTIAL'
    original = json.loads(envelopes[0]['choices'][0]['message']['content'])
    assert answer.missing_evidence == original['missing_evidence']
    assert answer.completion['missing_evidence'] == original['missing_evidence']
    assert answer.completion['verification_errors']
    assert answer.failure.code == ('CITATION_VALIDATION_FAILED' if format_error else provider_code)
    assert records[-1]['provider_failure']['code'] == provider_code
    assert answer.failure.detail == records[-1]['provider_failure']['detail']
    assert records[0]['response'] == envelopes[0]
    assert records[-1]['response'] == (
        None if mode in {'network', 'unavailable', 'budget', 'cancel'} else envelopes[-1]
    )
    if mode in {'budget', 'cancel'}:
        assert answer.failure.category == ('BUDGET' if mode == 'budget' else 'CANCELLED')
    assert records[-1]['retained_attempt_id'] == records[0]['attempt_id']
    assert len(calls) == ctx.ledger.usage.model_calls == ctx.ledger.usage.http_requests == 2
    assert len(service.index.queries) == 1
    assert ctx.ledger.usage.corrections == ctx.ledger.usage.output_recoveries == 0
    if os.environ.get('C47_EVIDENCE_DIR'):
        (Path(os.environ['C47_EVIDENCE_DIR']) / f'provider-{mode}.json').write_text(json.dumps({
            'boundary': 'actual provider + MockTransport; no external network; no semantic truth assertion',
            'requests': calls, 'audits': records, 'answer': answer.model_dump(mode='json'),
            'usage': ctx.ledger.snapshot().model_dump(mode='json'),
        }, ensure_ascii=False, indent=2) + '\n')
