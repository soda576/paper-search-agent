"""Offline C59 replay and coherent re-review through the real provider/validator."""
import json
from pathlib import Path

import httpx
import pytest

from paper_search.research import completion as c
from paper_search.research.models import AnswerRequirement, EvidenceAnswer
from paper_search.research.providers import OpenAICompatibleResearchModel
from tests.research import fakes
from tests.research.replay import load_replay

OUT = Path('artifacts/c60-coherent-completion-20261028/r1-c60-replays')
OUT.mkdir(parents=True, exist_ok=True)
ACTUAL = Path(__file__).parent / 'fixtures/c60-c59.json'


def packet(output):
    return {'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(output)}}],
            'usage': {'prompt_tokens': 20, 'completion_tokens': 30}}


def actual_fixture(index):
    fixture = load_replay(ACTUAL)[index]
    return (EvidenceAnswer.model_validate(fixture['answer']), fixture['task'],
            fixture['source'], fixture['private'])


async def run_review(answer, task, source, responses, *, ctx=None, on_call=None):
    calls, records = [], []
    before = answer.model_dump(mode='json')

    async def respond(request):
        body = json.loads(request.content)
        calls.append(body)
        if on_call:
            await on_call(len(calls))
        assert len(calls) <= len(responses), 'unexpected extra correction/model call'
        return httpx.Response(200, json=responses[len(calls) - 1])

    model = OpenAICompatibleResearchModel('https://offline.invalid', 'offline', None,
                                          transport=httpx.MockTransport(respond))
    ctx = ctx or fakes.job_context()
    result = await c.review_completion(task['question'], answer.claims, answer.citations, model, ctx,
        requirements=[AnswerRequirement.model_validate(r) for r in task['answer_requirements']],
        constraints=task.get('constraints', []), observer=records.append,
        source_context=source['source_context'], validated_citations=answer.citations)
    assert answer.model_dump(mode='json') == before
    assert ctx.ledger.usage.output_recoveries == 0
    assert ctx.ledger.usage.model_calls == ctx.ledger.usage.http_requests == len(calls)
    assert all(not row['pending'] for row in ctx.ledger.breakdown().values())
    return result, calls, records, ctx


# Explicit offline semantic judgments, not a runtime role rewriting algorithm.
# Every row lists original claim ordinal and literal subject/predicate/target.
RELATIONS = [
    [
        [(0, '证据学习框架', '同时量化', '抑郁严重程度以及 aleatoric 与 epistemic 两类不确定性'),
         (1, 'Frequency-aware Feature Extraction 模块', '分离', '多尺度行为线索'),
         (1, 'Disentangled Evidential Learning 模块', '分离', '共享共识与私有细节'),
         (1, 'Trustworthy Evidential Regression 模块', '联合输出',
          '抑郁分数及其 aleatoric 与 epistemic 不确定性'),
         (2, 'Disentangled Evidential Learning', '防止', '重复计算重叠信息'),
         (3, 'Frequency-aware Feature Extraction 模块', '过滤', '任务无关伪影')],
        [(4, 'MLlm-DR', '生成', '抑郁分数及相应的评估理由'),
         (5, 'LQ-former', '提取', '抑郁相关线索'),
         (5, 'LQ-former', '映射为', 'LLM 可处理的表示'),
         (5, '微调 LLMs', '输出', '抑郁分数与评估理由'),
         (6, '多任务优化', '联合学习', '理由生成与分数回归'),
         (7, '知识蒸馏', '使其具备', '临床对齐的推理能力')],
        [(8, 'EviDep', '作为可信性核心',
          '不确定性量化（NIG 分布、aleatoric 与 epistemic 不确定性）和证据引导的贝叶斯融合'),
         (8, '解耦共享/私有表示', '防止', '重复计数'),
         (8, '知识蒸馏', '获得', '临床对齐推理'),
         (8, '联合理由生成与分数回归的多任务优化', '提升', '可解释性')],
    ],
    [
        [(0, 'Trustworthy Evidential Regression 模块', '联合输出',
          '抑郁分数及其对应的 aleatoric 与 epistemic 不确定性'),
         (1, 'Disentangled Evidential Learning', '防止', '重复计算重叠信息')],
        [(2, 'Disentangled Evidential Learning 策略', '强制进行', '显式去相关'),
         (2, 'Disentangled Evidential Learning 策略', '分离', '跨模态共享共识与模态特有行为细节'),
         (3, 'Frequency-aware Feature Extraction 模块', '动态解耦', '稳定的宏观情感基线与瞬时的微观行为爆发'),
         (3, 'Frequency-aware Feature Extraction 模块', '过滤', '任务无关伪影')],
        [(6, 'LQ-former', '尊重', '数据隐私'),
         (7, 'MLlm-DR', '生成', '抑郁分数及相应评估理由')],
        [(4, '知识蒸馏', '迁移到', '更小、可部署的 LLM'),
         (4, '知识蒸馏', '使其具备', '临床对齐的推理能力'),
         (5, '多任务优化', '联合学习', '理由生成与分数回归'),
         (5, '多任务优化', '促进', '一致性并提升可解释性')],
    ],
]


def coherent_review(index, answer, task, source):
    original = json.loads(source['response']['choices'][0]['message']['content'])
    checks = []
    for req, rows in zip(task['answer_requirements'], RELATIONS[index], strict=True):
        items, witnesses, ids = [], [], []
        for ordinal, subject, predicate, target in rows:
            claim = answer.claims[ordinal]
            cid = str(claim.id)
            ids.append(cid)
            items.append({'subject': subject, 'target': target})
            witnesses.append({'item_index': len(items) - 1, 'claim_id': cid,
                'answer_quote': claim.text, 'relation': predicate, 'subject_quote': subject,
                'target_quote': target, 'relation_quote': predicate, 'mapping': 'DIRECT'})
        checks.append({'requirement_id': req['id'], 'complete': True, 'supported': True,
            'claim_ids': list(dict.fromkeys(ids)), 'items': items, 'witnesses': witnesses,
            'missing_evidence': [], 'verification_errors': []})
    return {'complete': True, 'claim_ids': [str(claim.id) for claim in answer.claims],
            'claim_reviews': original['claim_reviews'], 'requirements': checks,
            'missing_evidence': [], 'verification_errors': [],
            'rejected_claim_ids': [], 'unverified_claim_ids': []}


@pytest.mark.asyncio
@pytest.mark.parametrize('index', [0, 1])
async def test_actual_old_responses_stay_pending(index):
    answer, task, source, private = actual_fixture(index)
    result, calls, records, ctx = await run_review(answer, task, source,
        [source['response'], private['response']])
    assert not result.complete and result.verification_errors
    assert not result.missing_evidence and not result.rejected_claim_ids
    assert len(calls) == 2 and ctx.ledger.usage.corrections == 1
    assert records[0]['response'] == source['response']
    assert records[1]['response'] == private['response']
    (OUT / f'original-replay-{index}.json').write_text(json.dumps({
        'review': result.model_dump(mode='json'), 'records': records,
        'usage': ctx.ledger.usage.model_dump(mode='json')}, ensure_ascii=False, indent=2, default=str))


@pytest.mark.asyncio
@pytest.mark.parametrize('index', [0, 1])
async def test_actual_claims_accept_coherent_full_review(index):
    answer, task, source, _ = actual_fixture(index)
    full = coherent_review(index, answer, task, source)
    result, calls, records, ctx = await run_review(answer, task, source,
        [source['response'], packet(full)])
    assert result.complete, result.model_dump()
    assert not result.missing_evidence and not result.verification_errors
    assert len(calls) == 2 and ctx.ledger.usage.corrections == 1
    assert all('CompletionReview' in call['messages'][0]['content'] for call in calls)
    assert records[1]['review_phase'] == 'coherent_completion_review'
    assert records[1]['semantic_support_rechecked'] is True
    assert records[0]['response'] == source['response'] and records[1]['response'] == packet(full)
    (OUT / f'coherent-replay-{index}.json').write_text(json.dumps({
        'review': result.model_dump(mode='json'), 'records': records,
        'usage': ctx.ledger.usage.model_dump(mode='json')}, ensure_ascii=False, indent=2, default=str))


def mutate_review(full, case):
    check = full['requirements'][1]
    if case == 'unanswered':
        check['complete'] = False
        check['missing_evidence'] = ['The requested purpose is absent']
    elif case == 'unsupported':
        full['claim_reviews'][0]['supported'] = False
        full['claim_reviews'][0]['reason'] = 'The concrete quote contradicts the claim'
    elif case in ('unverified', 'rejected'):
        full[f'{case}_claim_ids'] = [full['claim_reviews'][0]['claim_id']]
        if case == 'rejected':
            full['claim_reviews'][0].update(supported=False, reason='Rejected by semantic re-review')
    elif case == 'missing_requirement':
        full['requirements'].pop()
    elif case == 'duplicate_requirement':
        full['requirements'].append(full['requirements'][0])
    elif case == 'extra_requirement':
        extra = dict(full['requirements'][0], requirement_id='outside-question')
        full['requirements'].append(extra)
    elif case == 'duplicate_claim':
        full['claim_reviews'].append(full['claim_reviews'][0])
    elif case == 'out_of_scope':
        full['requirements'][0].update(claim_ids=check['claim_ids'], items=check['items'],
                                       witnesses=check['witnesses'])
    elif case == 'missing_paper_edge':
        full['requirements'][2].update(claim_ids=check['claim_ids'], items=check['items'],
                                       witnesses=check['witnesses'])
    elif case == 'unknown_claim':
        check['witnesses'][0]['claim_id'] = 'invented-claim'
    elif case == 'illegal_context':
        full['claim_reviews'][0]['context_chunk_ids'] = ['outside-locked-context']
    elif case == 'mismatch':
        check['witnesses'][0]['subject_quote'] = 'LQ-former'
    elif case == 'boundary':
        w = check['witnesses'][3]
        check['items'][3]['subject'] = w['subject_quote'] = 'MLlm-DR'
    elif case == 'narrow_quote':
        check['witnesses'][0]['answer_quote'] = check['witnesses'][0]['target_quote']
    elif case == 'source_substitute':
        check['witnesses'][0]['answer_quote'] = 'Source-only words absent from the answer'
    elif case == 'top_incomplete':
        full['complete'] = False
    else:
        raise AssertionError(case)


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['unanswered', 'unsupported', 'unverified', 'rejected',
    'missing_requirement', 'duplicate_requirement', 'extra_requirement', 'duplicate_claim',
    'unknown_claim', 'illegal_context', 'mismatch', 'boundary', 'source_substitute', 'top_incomplete',
    'out_of_scope', 'missing_paper_edge', 'narrow_quote'])
async def test_second_review_keeps_semantics_and_strict_structure(case):
    answer, task, source, _ = actual_fixture(0)
    full = coherent_review(0, answer, task, source)
    mutate_review(full, case)
    result, calls, records, ctx = await run_review(answer, task, source, [source['response'], packet(full)])
    assert not result.complete
    assert len(calls) == 2 and ctx.ledger.usage.corrections == 1
    assert records[1]['semantic_support_rechecked'] is True
    if case in ('unsupported', 'rejected'):
        assert str(answer.claims[0].id) in result.rejected_claim_ids
        assert str(answer.claims[0].id) not in result.claim_ids
        assert not result.requirements[0].supported and result.missing_evidence
    elif case == 'unanswered':
        assert any('requested purpose is absent' in gap for gap in result.missing_evidence)
    else:
        assert not result.missing_evidence, result.missing_evidence
    if case in ('unverified', 'rejected'):
        assert str(answer.claims[0].id) in getattr(result, f'{case}_claim_ids')
    (OUT / f'negative-{case}.json').write_text(json.dumps({
        'result': result.model_dump(mode='json'), 'usage': ctx.ledger.usage.model_dump(mode='json'),
        'calls': len(calls)}, ensure_ascii=False, indent=2))


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['valid', 'unanswered', 'unsupported', 'unverified'])
async def test_normal_or_semantically_incomplete_first_review_has_no_extra_call(case):
    answer, task, source, _ = actual_fixture(0)
    full = coherent_review(0, answer, task, source)
    if case != 'valid':
        mutate_review(full, case)
        # Even an additional anchor error must not erase a known semantic gap.
        full['requirements'][1]['witnesses'] = []
    result, calls, _, ctx = await run_review(answer, task, source, [packet(full)])
    assert result.complete == (case == 'valid')
    assert len(calls) == 1 and ctx.ledger.usage.corrections == 0


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['model_budget', 'http_budget', 'tokens', 'corrections', 'held',
                                 'cancel', 'delay', 'provider_failure'])
async def test_recheck_resource_boundaries_keep_pending(case):
    import asyncio

    answer, task, source, _ = actual_fixture(0)
    full = coherent_review(0, answer, task, source)
    cancelled = [False]
    ctx = fakes.job_context(cancel=lambda: cancelled[0])
    held = {}

    async def on_call(number):
        if number == 1:
            if case == 'model_budget':
                ctx.ledger.budget.max_model_calls = 1
            elif case == 'http_budget':
                ctx.ledger.budget.max_http_requests = 1
            elif case == 'corrections':
                ctx.ledger.budget.max_corrections = 0
            elif case == 'delay':
                ctx.deadline = ctx.ledger.now() + 0.04
            elif case == 'tokens':
                # This first send already has its token reservation. On settlement
                # the remaining token capacity cannot fit the second full prompt.
                ctx.ledger.budget.max_model_tokens = 100
            elif case == 'held':
                ctx.ledger.usage.held_model_calls = ctx.ledger.budget.max_model_calls - 1
                ctx.ledger.usage.held_http_requests = ctx.ledger.budget.max_http_requests - 1
                held.update(model=ctx.ledger.usage.held_model_calls, http=ctx.ledger.usage.held_http_requests)
        elif case == 'cancel':
            cancelled[0] = True
        elif case == 'delay':
            await asyncio.sleep(0.1)  # real time_limit interrupts the mocked in-flight send
        elif case == 'provider_failure':
            raise httpx.ReadTimeout('offline delayed provider')

    result, calls, _, ctx = await run_review(answer, task, source,
        [source['response'], packet(full)], ctx=ctx, on_call=on_call)
    assert not result.complete and result.verification_errors
    assert not result.missing_evidence and not result.rejected_claim_ids and not result.unverified_claim_ids
    expected = 2 if case in ('cancel', 'delay', 'provider_failure') else 1
    assert len(calls) == expected
    assert ctx.ledger.usage.corrections <= 1
    if held:
        assert ctx.ledger.usage.held_model_calls == held['model']
        assert ctx.ledger.usage.held_http_requests == held['http']
    (OUT / f'resource-{case}.json').write_text(json.dumps({
        'result': result.model_dump(mode='json'), 'usage': ctx.ledger.usage.model_dump(mode='json'),
        'budget': ctx.ledger.breakdown(), 'calls': len(calls)}, ensure_ascii=False, indent=2))


@pytest.mark.parametrize('reverse', [False, True])
def test_ordered_respective_relation_guard_is_shared(reverse):
    text = 'prism and lens filter signals and details respectively'
    check = c.RequirementReview(requirement_id='r', claim_ids=['c'],
        items=[{'subject': 'prism', 'target': 'signals'}, {'subject': 'lens', 'target': 'details'}],
        witnesses=[{'item_index': i, 'claim_id': 'c', 'answer_quote': text, 'relation': 'filter',
            'subject_quote': subject, 'target_quote': target, 'relation_quote': 'filter',
            'mapping': 'RESPECTIVE'} for i, (subject, target) in enumerate(
                [('prism', 'details' if reverse else 'signals'),
                 ('lens', 'signals' if reverse else 'details')])])
    if reverse:
        check.items[0].target, check.items[1].target = 'details', 'signals'
    assert c._witnesses_cover(check, {'c': {'text': text, 'kind': 'PAPER_FACT',
        'sources': [{'paper_id': 'p'}]}}, {'p'}) is not reverse


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['direct', 'coherent', 'mismatch', 'boundary', 'unsupported',
                                 'unverified', 'missing_requirement', 'duplicate_requirement'])
async def test_controller_reopens_persisted_coherent_review(tmp_path, case):
    import re

    from paper_search.research.models import JobKind, PlanTask, ResearchPlan, TopicRead
    from paper_search.research.repository import ResearchRepository
    from tests.research.test_repair_regressions import build_real_stack

    services, repo, _ = build_real_stack(tmp_path)
    paper = repo.register_paper(fakes.fixture_papers()['a'], ['c60-offline'])
    text = 'Aurora uses a prism to filter signals; a lens reconstructs details'
    document = services['documents'].import_pdf(paper.id, fakes.write_pdf([[text]]), 'offline.pdf')
    ready = await services['documents'].ingest(document.id, fakes.job_context(), services['index'])
    task = PlanTask(question='Explain each mechanism and purpose', answer_requirements=[
        AnswerRequirement(id='method', description='Explain both mechanisms and purposes',
                          paper_ids=[paper.id])])
    topic = TopicRead(title='C60 offline', paper_ids=[paper.id],
        scope=[{'document_id': ready.id, 'index_id': ready.active_index_id}],
        plan=ResearchPlan(tasks=[task], revision=1), plan_revision=1)
    repo.save_topic(topic)
    calls, responses, fixed_inputs = [], [], []

    def respond(request):
        body = json.loads(request.content)
        schema = json.loads(body['messages'][0]['content'].split('\n', 1)[1])['title']
        prompt = body['messages'][-1]['content']
        calls.append(schema)
        if schema == 'DecisionDraft':
            if calls.count(schema) == 2:
                assert case == 'unsupported'  # factual gaps retain the existing decision flow
                output = {'action': 'STOP', 'reason': 'Source support is missing', 'args': {}}
            else:
                assert calls.count(schema) == 1
                output = {'action': 'ANSWER_QUESTION', 'reason': 'offline', 'args': {}}
        elif schema == 'AnswerDraft':
            sources = [(prefix, sid, source)
                       for prefix, raw in re.findall(r'quote prefix=([^\n]+)\n([^\n]+)', prompt)
                       for sid, source in json.loads(raw).items()]
            prefix, sid, source = next(row for row in sources if text in row[2]['text'])
            output = {'claims': [{'text': text, 'citations': [
                {'passage': source['passage'], 'quote': prefix + sid}]}]}
        elif schema == 'CompletionReview':
            prompt = body['messages'][1]['content']
            # Same original question/requirements/claims/sources in both prompts.
            fixed_inputs.append(prompt)
            assert fixed_inputs[0] == prompt
            supplied = json.loads(prompt.split('Evidence:\n', 1)[1])
            claim = supplied[0]
            check = {'requirement_id': 'method', 'complete': True, 'supported': True,
                'claim_ids': [claim['id']], 'items': [], 'witnesses': [], 'missing_evidence': [],
                'verification_errors': []}
            for i, (subject, predicate, target) in enumerate(
                    [('prism', 'filter', 'signals'), ('lens', 'reconstructs', 'details')]):
                check['items'].append({'subject': subject, 'target': target})
                check['witnesses'].append({'item_index': i, 'claim_id': claim['id'],
                    'answer_quote': text, 'relation': predicate, 'subject_quote': subject,
                    'relation_quote': predicate, 'target_quote': target, 'mapping': 'DIRECT'})
            output = {'complete': True, 'claim_ids': [claim['id']],
                'claim_reviews': [{'claim_id': claim['id'], 'supported': True,
                    'context_chunk_ids': [s['chunk_id'] for s in claim['sources']]}],
                'requirements': [check], 'missing_evidence': [], 'verification_errors': []}
            second = calls.count(schema) == 2
            if not second and case != 'direct':
                # The initial inventory mistakes a distant system for the acting lens.
                check['items'][1]['subject'] = 'Aurora'
                check['witnesses'][1]['subject_quote'] = 'Aurora'
            elif second:
                assert 'First review:' in body['messages'][-1]['content']
                if case == 'mismatch':
                    check['witnesses'][0]['subject_quote'] = 'lens'
                elif case == 'boundary':
                    check['items'][1]['subject'] = check['witnesses'][1]['subject_quote'] = 'Aurora'
                elif case == 'unsupported':
                    output['claim_reviews'][0].update(
                        supported=False, reason='Original quote does not support claim')
                elif case == 'unverified':
                    output['unverified_claim_ids'] = [claim['id']]
                elif case == 'missing_requirement':
                    output['requirements'] = []
                elif case == 'duplicate_requirement':
                    output['requirements'].append(check)
            responses.append(packet(output))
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
    review = state.task_completion_reviews[str(task.id)]
    accepted = case in ('direct', 'coherent')
    assert review['complete'] is accepted
    assert final.stop_reason == ('PLAN_COMPLETE' if accepted else
        'MODEL_STOPPED' if case == 'unsupported' else 'VERIFICATION_PENDING')
    assert calls.count('CompletionReview') == (1 if case == 'direct' else 2)
    assert final.usage.corrections == int(case != 'direct')
    assert final.usage.output_recoveries == 0
    assert final.usage.model_calls == final.usage.http_requests == len(calls)
    assert final.usage == state.usage
    answers = reopened.answers_for_job(job.id)
    assert len(answers) == 1 and answers[0].status == ('ANSWERED' if accepted else 'PARTIAL')
    if case == 'unsupported':
        assert review['rejected_claim_ids'] and review['missing_evidence']
    elif case == 'unverified':
        assert review['unverified_claim_ids']
    else:
        assert answers[0].claims[0].text == text
    # Original answer is audit evidence; rejected/unverified claims are filtered
    # by the existing report consumer, rather than destroying the raw answer.
    report = reopened.report(state.report_id)
    assert bool(report.claims) == (case not in ('unsupported', 'unverified'))
    if case != 'unsupported':
        assert not review['missing_evidence'] and not state.task_missing_evidence.get(str(task.id))
    events = reopened.events(job.id)
    records = [e.payload for e in events if e.payload.get('review_phase') in
               ('source_review', 'coherent_completion_review')]
    assert len(records) == len(responses)
    assert [r['response'] for r in records] == responses
    assert not any(e.payload.get('review_phase') == 'witness_only_repair' for e in events)
    if case != 'direct':
        assert records[1]['semantic_support_rechecked'] is True
    if answers[0].citations:
        assert all(s.quoted_span == text for s in answers[0].citations)
    (OUT / f'controller-{case}.json').write_text(json.dumps({
        'calls': calls, 'review': review, 'state': final.state, 'stop_reason': final.stop_reason,
        'usage': final.usage.model_dump(mode='json'), 'budget': state.budget.model_dump(mode='json'),
        'records': records, 'answer': answers[0].model_dump(mode='json'),
        'report': report.model_dump(mode='json'), 'reopened': True,
    }, ensure_ascii=False, indent=2, default=str))
