"""Offline full-review transport shared by migrated C54/C58 contracts."""
import copy
import json
from pathlib import Path

import httpx

from paper_search.research import completion
from paper_search.research.models import AnswerRequirement, EvidenceAnswer
from paper_search.research.providers import OpenAICompatibleResearchModel
from tests.research import fakes


def packet(output):
    return {'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(output)}}],
            'usage': {'prompt_tokens': 20, 'completion_tokens': 30}}


async def replay(fixture, second):
    answer = EvidenceAnswer.model_validate(fixture['answer'])
    before = answer.model_dump(mode='json')
    calls, records = [], []
    responses = [fixture['source_response'], second]

    def respond(request):
        body = json.loads(request.content)
        calls.append(body)
        assert len(calls) <= 2
        assert 'CompletionReview' in body['messages'][0]['content']
        assert calls[0]['messages'][1] == body['messages'][1]
        if len(calls) == 2:
            assert 'First review:' in body['messages'][-1]['content']
            assert 'Validation errors:' in body['messages'][-1]['content']
        return httpx.Response(200, json=responses[len(calls) - 1])

    model = OpenAICompatibleResearchModel('https://offline.invalid', 'offline', None,
                                          transport=httpx.MockTransport(respond))
    ctx = fakes.job_context()
    result = await completion.review_completion(fixture['question'], answer.claims, answer.citations,
        model, ctx, requirements=[AnswerRequirement.model_validate(r) for r in fixture['requirements']],
        source_context=fixture['source_context'], validated_citations=answer.citations,
        observer=records.append)
    assert answer.model_dump(mode='json') == before
    assert ctx.ledger.usage.model_calls == ctx.ledger.usage.http_requests == len(calls) == 2
    assert ctx.ledger.usage.corrections == 1 and ctx.ledger.usage.output_recoveries == 0
    assert not any(row['pending'] for row in ctx.ledger.breakdown().values())
    assert [r['response'] for r in records] == responses
    assert records[1]['review_phase'] == 'coherent_completion_review'
    assert records[1]['semantic_support_rechecked'] is True
    return result, calls, records, ctx


async def review_checks(text, first, second):
    """Use real citation/context identities with an explicitly synthetic semantic judgment."""
    template = json.loads((Path(__file__).parent / 'fixtures/c54-c53-private.json').read_text())[0]
    answer = EvidenceAnswer.model_validate(template['answer'])
    claim = answer.claims[0].model_copy(deep=True, update={'text': text})
    citation = next(c for c in answer.citations if c.id == claim.citation_ids[0])
    claim.citation_ids = [citation.id]
    cid = str(claim.id)

    def full(checks):
        output = completion.CompletionReview(complete=True, claim_ids=[cid], claim_reviews=[
            completion.ClaimSupportReview(claim_id=cid, supported=True,
                                          context_chunk_ids=[citation.chunk_id])])
        for check in checks:
            check = check.model_copy(deep=True, update={'claim_ids': [cid]})
            for witness in check.witnesses:
                witness.claim_id = cid
            output.requirements.append(check)
        return output.model_dump(mode='json')

    fixture = copy.deepcopy(template)
    fixture['answer'] = {'claims': [claim.model_dump(mode='json')],
                         'citations': [citation.model_dump(mode='json')]}
    fixture['requirements'] = [{'id': check.requirement_id, 'description': 'Explain each local relation',
                                'paper_ids': [str(citation.paper_id)]} for check in first]
    fixture['source_response'] = packet(full(first))
    return await replay(fixture, packet(full(second)))
