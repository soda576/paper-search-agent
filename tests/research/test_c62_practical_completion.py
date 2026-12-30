"""Three offline acceptance groups for practical semantic completion."""
import copy
import json
import re
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from paper_search.research import completion as c
from paper_search.research.api import build_research_router
from paper_search.research.models import (
    AnswerRequirement,
    EvidenceAnswer,
    JobKind,
    PlanTask,
    ResearchPlan,
    TopicRead,
)
from paper_search.research.providers import OpenAICompatibleResearchModel
from paper_search.research.repository import ResearchRepository
from tests.research import fakes
from tests.research.replay import load_replay
from tests.research.test_repair_regressions import build_real_stack

OUT = Path('artifacts/c62-practical-completion-20261028')
ROWS = load_replay(OUT / 'c61-replay-input.json')


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n')


def packet(output):
    return {'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(output)}}],
            'usage': {'prompt_tokens': 20, 'completion_tokens': 30}}


async def replay(row, response, *, structural_correction=False):
    answer = EvidenceAnswer.model_validate(row['answer'])
    before = answer.model_dump(mode='json')
    calls, records = [], []

    def respond(request):
        calls.append(json.loads(request.content))
        assert len(calls) <= (2 if structural_correction else 1), 'unexpected correction'
        return httpx.Response(200, json=response)

    model = OpenAICompatibleResearchModel('https://offline.invalid', 'offline', None,
                                         transport=httpx.MockTransport(respond))
    ctx = fakes.job_context()
    task, source = row['task'], row['source']
    result = await c.review_completion(task['question'], answer.claims, answer.citations, model, ctx,
        requirements=[AnswerRequirement.model_validate(r) for r in task['answer_requirements']],
        constraints=task.get('constraints', []), source_context=source['source_context'],
        validated_citations=answer.citations, observer=records.append)
    assert answer.model_dump(mode='json') == before
    assert ctx.ledger.usage.model_calls == ctx.ledger.usage.http_requests == len(calls)
    assert ctx.ledger.usage.corrections == int(structural_correction)
    assert ctx.ledger.usage.output_recoveries == 0
    assert all(not row['pending'] for row in ctx.ledger.breakdown().values())
    return result, calls, records, ctx


@pytest.mark.asyncio
async def test_c61_original_provider_replay():
    results = []
    for row in ROWS:
        response = row['source']['response']
        result, calls, records, ctx = await replay(row, response)
        assert result.complete, result.model_dump()
        assert not result.rejected_claim_ids and not result.unverified_claim_ids
        assert records[0]['response'] == response
        prompt = calls[0]['messages'][1]['content']
        evidence = json.loads(prompt.split('Evidence:\n', 1)[1])
        assert [x['text'] for x in evidence] == [x['text'] for x in row['answer']['claims']]
        context = row['source']['source_context']
        context_json = prompt.split('Locked source context:\n', 1)[1].split('\nEvidence:', 1)[0]
        assert json.loads(context_json) == context
        for claim in evidence:
            for source in claim['sources']:
                assert any(c._citation_in_context(
                    next(x for x in EvidenceAnswer.model_validate(row['answer']).citations
                         if str(x.id) == source['id']), chunk) for chunk in context)
        schema = json.loads(calls[0]['messages'][0]['content'].split('\n', 1)[1])
        assert 'items' not in schema['$defs']['RequirementReview']['properties']
        assert 'witnesses' not in schema['$defs']['RequirementReview']['properties']
        assert 'subject_quote' not in prompt and 'item_index' not in prompt
        results.append({'review': result.model_dump(mode='json'), 'records': records,
                        'usage': ctx.ledger.usage.model_dump(mode='json'), 'calls': len(calls),
                        'original_answer_and_response_unchanged': True,
                        'source_locations_and_semantic_inputs_checked': True})
    save('c61-original-replay.json', results)


@pytest.mark.asyncio
async def test_substantive_gaps_stay_incomplete():
    cases = ['unanswered', 'unsupported', 'missing_paper_edge', 'wrong_paper',
             'unknown_req', 'duplicate_req', 'missing_req', 'unknown_claim', 'duplicate_claim',
             'duplicate_claim_review', 'illegal_context', 'source_substitute', 'unverified']
    results = {}
    for case in cases:
        row = copy.deepcopy(ROWS[0])
        review = json.loads(row['source']['response']['choices'][0]['message']['content'])
        for check in review['requirements']:
            check.pop('items', None)
            check.pop('witnesses', None)
        check = review['requirements'][0]
        if case in ('unanswered', 'source_substitute'):
            check.update(complete=False,
                         missing_evidence=['Requested pairing/purpose absent from claim text'])
            if case == 'source_substitute':
                for claim in row['answer']['claims']:
                    claim['text'] = 'EviDep; MLlm-DR; LQ-former'
                # Explicit offline semantic judgment: sources cannot answer for these names.
                for support in review['claim_reviews']:
                    support.update(supported=True)
        elif case == 'unsupported':
            review['claim_reviews'][0].update(supported=False, reason='Quote does not support claim')
        elif case == 'missing_paper_edge':
            review['requirements'][2]['claim_ids'] = check['claim_ids']
        elif case == 'wrong_paper':
            check['claim_ids'] = review['requirements'][1]['claim_ids']
        elif case == 'unknown_req':
            check['requirement_id'] = 'unknown'
        elif case == 'duplicate_req':
            review['requirements'].append(copy.deepcopy(check))
        elif case == 'missing_req':
            review['requirements'].pop()
        elif case == 'unknown_claim':
            check['claim_ids'] = ['unknown']
        elif case == 'duplicate_claim':
            check['claim_ids'] *= 2
        elif case == 'duplicate_claim_review':
            review['claim_reviews'].append(copy.deepcopy(review['claim_reviews'][0]))
        elif case == 'illegal_context':
            review['claim_reviews'][0]['context_chunk_ids'] = ['outside']
        elif case == 'unverified':
            review['unverified_claim_ids'] = [review['claim_reviews'][0]['claim_id']]
        result, calls, _, ctx = await replay(row, packet(review),
                                             structural_correction=case == 'duplicate_claim')
        assert not result.complete, case
        assert result.missing_evidence or result.verification_errors, case
        results[case] = {'review': result.model_dump(mode='json'), 'calls': len(calls),
                         'corrections': ctx.ledger.usage.corrections}
    save('substantive-counterexamples.json', results)


@pytest.mark.asyncio
@pytest.mark.parametrize('missing', [False, True])
async def test_controller_report_export(tmp_path, missing):
    services, repo, _ = build_real_stack(tmp_path)
    paper = repo.register_paper(fakes.fixture_papers()['a'], ['c62-offline'])
    text = 'Aurora uses a prism to filter signals; a lens reconstructs details'
    document = services['documents'].import_pdf(paper.id, fakes.write_pdf([[text]]), 'offline.pdf')
    ready = await services['documents'].ingest(document.id, fakes.job_context(), services['index'])
    task = PlanTask(question='Explain each mechanism and purpose', answer_requirements=[
        AnswerRequirement(id='method', description='Explain both mechanisms and purposes',
                          paper_ids=[paper.id])])
    topic = TopicRead(title='C62 offline', paper_ids=[paper.id],
        scope=[{'document_id': ready.id, 'index_id': ready.active_index_id}],
        plan=ResearchPlan(tasks=[task], revision=1), plan_revision=1)
    repo.save_topic(topic)
    calls = []

    def respond(request):
        body = json.loads(request.content)
        schema = json.loads(body['messages'][0]['content'].split('\n', 1)[1])['title']
        prompt = body['messages'][-1]['content']
        calls.append(schema)
        if schema == 'DecisionDraft':
            stop = calls.count(schema) > 1
            assert not stop or missing
            output = {'action': 'STOP' if stop else 'ANSWER_QUESTION', 'reason': 'offline', 'args': {}}
        elif schema == 'AnswerDraft':
            sources = [(prefix, sid, source)
                       for prefix, raw in re.findall(r'quote prefix=([^\n]+)\n([^\n]+)', prompt)
                       for sid, source in json.loads(raw).items()]
            prefix, sid, source = next(row for row in sources if text in row[2]['text'])
            output = {'claims': [{'text': 'Aurora uses a prism to filter signals' if missing else text,
                       'citations': [{'passage': source['passage'], 'quote': prefix + sid}]}]}
        elif schema == 'CompletionReview':
            claim = json.loads(prompt.split('Evidence:\n', 1)[1])[0]
            gaps = ['Lens purpose is missing from answer'] if missing else []
            output = {'complete': not missing, 'claim_ids': [claim['id']],
                'claim_reviews': [{'claim_id': claim['id'], 'supported': True,
                    'context_chunk_ids': [s['chunk_id'] for s in claim['sources']]}],
                'requirements': [{'requirement_id': 'method', 'complete': not missing,
                    'supported': True, 'claim_ids': [claim['id']], 'missing_evidence': gaps}],
                'missing_evidence': gaps}
        else:
            assert schema == 'ReportDraft'
            output = {'missing_evidence': []}
        return httpx.Response(200, json=packet(output))

    model = OpenAICompatibleResearchModel('https://offline.invalid', 'offline', None,
                                         transport=httpx.MockTransport(respond))
    for key in ('controller', 'qa', 'comparison', 'reports'):
        services[key].model = model
    job = services['jobs'].submit(JobKind.RESEARCH, {'topic_id': str(topic.id)})
    await services['jobs'].drain(timeout=3)
    reopened = ResearchRepository(repo.path)
    final, state = reopened.job(job.id), reopened.load_state(job.id)
    answers = reopened.answers_for_job(job.id)
    report = reopened.report(state.report_id)
    assert final.stop_reason == ('MODEL_STOPPED' if missing else 'PLAN_COMPLETE')
    assert len(answers) == 1 and answers[0].status == ('PARTIAL' if missing else 'ANSWERED')
    assert state.task_completion_reviews[str(task.id)]['complete'] is (not missing)
    assert calls.count('CompletionReview') == 1
    assert final.usage.corrections == final.usage.output_recoveries == 0
    assert final.usage.model_calls == final.usage.http_requests == len(calls)
    assert final.usage == state.usage and final.usage.held_model_calls == 0
    assert report.claims and report.citations and 'filter signals' in report.markdown
    assert bool(report.missing_evidence) is missing
    label = 'missing' if missing else 'normal'
    app = FastAPI()
    app.include_router(build_research_router(services))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url='http://offline.invalid') as client:
        exported = await client.get(f'/api/v1/research/reports/{report.id}/export')
    assert exported.status_code == 200 and exported.text == report.markdown
    assert 'attachment;' in exported.headers['content-disposition']
    (OUT / f'controller-{label}-export.md').write_text(exported.text)
    save(f'controller-{label}.json', {'calls': calls, 'job': final.model_dump(mode='json'),
        'review': state.task_completion_reviews[str(task.id)],
        'answer': answers[0].model_dump(mode='json'), 'report': report.model_dump(mode='json'),
        'persisted_reopened': True, 'export_http_status': exported.status_code})
