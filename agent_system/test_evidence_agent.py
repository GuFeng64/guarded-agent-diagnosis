# -*- coding: utf-8 -*-
"""test_evidence_agent.py — 第 1 步·1e：取证 Agent 的验收测试（A1-A4 机制部分）

## 对应章程 7.2 ① 的验收表
    A1 工具被真实调用，且检索关键词入日志
    A2 案例检索按折留出（断言生效）
    A3 引用可解析（标准条目 id → 引用字符串）
    A4 伪造可检出：检索白名单外的数字仍被 G5 拒绝（阴性对照）

## 额外覆盖
    · 无对应语料时，工具不出现在 registry / schema 中
    · trace 记录数值（含标准条文里的 3.1）
    · G8 对不可解析的引用报错
"""
from __future__ import annotations

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, 'agents'),
           os.path.join(os.path.dirname(_HERE), 'code')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agents.a5_guarded import Guard, Proposal, Tools          # noqa: E402
from evidence_corpus import CaseCorpus, StandardCorpus        # noqa: E402

TGT = ['Fat', 'Prot', 'Lact', 'TS', 'Urea']
REPORTABLE = ['Fat', 'Prot', 'TS']


def _mk_ctx():
    return {
        'targets': list(TGT),
        'lo': np.array([3.90, 3.30, 4.60, 13.60, 25.0]),
        'hi': np.array([4.30, 3.50, 4.90, 14.10, 31.0]),
        'sigma': np.array([0.05, 0.03, 0.04, 0.07, 0.80]),
        'q': np.array([0.31, 0.11, 0.16, 0.35, 8.25]),
        'yhat': np.array([4.10, 3.40, 4.75, 13.85, 28.0]),
        'grades': {t: {'code': 'report' if t in REPORTABLE else 'reject',
                       'reportable': t in REPORTABLE,
                       'rpd': 5.25 if t == 'Fat' else 1.6,
                       'r2': 0.96 if t == 'Fat' else 0.13} for t in TGT},
        'grade_thr': {'Fat': (4.0, 4.5, 5.0), 'Prot': (3.4, 3.7, 4.0),
                      'TS': (13.5, 14.5, 15.5), 'Lact': (), 'Urea': ()},
        'compliance': {'Fat': 3.1, 'Prot': 2.9, 'TS': None,
                       'Lact': None, 'Urea': None},
        'regret': {t: {'report': 0.19, 'retest': 0.20, 'reference': 0.60}
                   for t in REPORTABLE},
        'degraded': False,
        'missing': [],
    }


def _mk_cases(n=40, nt=5, seed=0):
    rng = np.random.default_rng(seed)
    Y = rng.normal(4.0, 0.5, (n, nt))
    yhat = Y + rng.normal(0, 0.2, (n, nt))
    q = np.array([0.31, 0.11, 0.16, 0.35, 8.25])
    idx = np.arange(n)
    folds = []
    for fi in range(5):
        te = idx[fi::5]
        folds.append((np.setdiff1d(idx, te), te))
    return CaseCorpus.build(Y, yhat, q, TGT, folds,
                            grade_thr={'Fat': (4.0, 4.5, 5.0),
                                       'Prot': (3.4, 3.7, 4.0),
                                       'TS': (13.5, 14.5, 15.5)},
                            reportable=REPORTABLE)


def main() -> int:
    ok, fail = 0, []

    def chk(name, cond):
        nonlocal ok
        if cond:
            ok += 1
        else:
            fail.append(name)

    SC = StandardCorpus()
    CC = _mk_cases()
    ctx = _mk_ctx()

    # ================= A1 工具被调用并记录 trace =================
    T = Tools(ctx, standard_corpus=SC, case_corpus=CC.for_fold(0), fold_k=0)
    chk('A1 registry 含两个取证工具',
        'search_standard' in T.registry()
        and 'search_similar_cases' in T.registry())

    r1 = T.call('search_standard', {'query': '脂肪 限值', 'target': 'Fat'})
    chk('A1 search_standard 有返回', r1.get('available') is True
        and r1.get('n_hits', 0) > 0)
    chk('A1 返回带标准名与要求原文',
        all(h.get('standard') and h.get('requirement') for h in r1['hits']))
    chk('A1 返回带 verify 字段（标明待核对项）',
        all('verify' in h for h in r1['hits']))

    r2 = T.call('search_similar_cases', {'target': 'Fat'})
    chk('A1 search_similar_cases 有返回',
        r2.get('available') is True and r2.get('n_cases', 0) > 0)
    chk('A1 案例含事后实测值与结果',
        all('ref_value' in c and 'grade_ok' in c for c in r2['cases']))

    chk('A1 trace 记录了两次调用', len(T.trace) == 2)
    chk('A1 trace 记录检索关键词',
        any('query' in rec.get('args', {}) for rec in T.trace))

    # ================= A2 按折留出 =================
    chk('A2 检索结果不含第 0 折',
        all(c['fold'] != 0 for c in r2['cases']))

    # ---- A2 的结构性保证：全库检索也必须排除第 0 折 ----
    # 即使传入完整库（未 for_fold），工具层传 exclude_fold=fold_k 也过滤掉了
    T_full_lib = Tools(ctx, case_corpus=CC, fold_k=0)
    leaked = []
    for yh in np.linspace(2.0, 6.0, 40):
        c2 = dict(ctx)
        c2['yhat'] = np.array([yh, 3.40, 4.75, 13.85, 28.0])
        c2['lo'] = np.array([yh - 0.31, 3.30, 4.60, 13.60, 25.0])
        c2['hi'] = np.array([yh + 0.31, 3.50, 4.90, 14.10, 31.0])
        Tx = Tools(c2, case_corpus=CC, fold_k=0)
        leaked += [c['case_id'] for c in
                   Tx.search_similar_cases('Fat')['cases']
                   if c['fold'] == 0]
    chk('A2 结构性留出：全库 + 40 次不同查询，零泄漏', leaked == [])

    # ---- A2 的纵深防御：断言本身必须能检出人为泄漏 ----
    fake_leak = [{'case_id': 'S000', 'fold': 0}]
    caught = False
    try:
        CC.assert_no_leak(0, fake_leak)
    except AssertionError:
        caught = True
    chk('A2 阴性对照：断言能检出人为泄漏', caught)

    # ================= A3 引用可解析 =================
    eid = r1['hits'][0]['id']
    chk('A3 引用可解析', SC.resolve_citation(eid) is not None)
    chk('A3 未知引用返回 None', SC.resolve_citation('no_such_id') is None)

    # G8：不可解析的引用必须被抓
    g = Guard()
    p_bad = Proposal(actions={'Fat': 'report'}, source='llm',
                     citations=['no_such_id'])
    res = g.check(p_bad, ctx, resolver=SC.resolve_citation)
    chk('A3 G8 检出不可解析引用',
        res.checked.get('G8_citations_resolvable') is False and not res.ok)

    p_ok = Proposal(actions={'Fat': 'report'}, source='llm', citations=[eid])
    res2 = g.check(p_ok, ctx, resolver=SC.resolve_citation)
    chk('A3 G8 合法引用通过', res2.checked.get('G8_citations_resolvable') is True)

    # 未提供 resolver 时 G8 跳过
    res3 = g.check(p_bad, ctx)
    chk('A3 无 resolver 时跳过 G8',
        res3.checked.get('G8_citations_resolvable') is True)

    # ================= A4 伪造可检出（阴性对照）=================
    # ① 引用检索结果里出现过的数值（3.1，来自国标条文）⇒ 应通过
    p_legal = Proposal(
        actions={'Fat': 'report'}, source='llm',
        raw='脂肪含量 3.1 g/100g 是国标下限',
        citations=[eid])
    res4 = g.check(p_legal, ctx, extra_numbers=T.trace_numbers(),
                   resolver=SC.resolve_citation)
    chk('A4 引用检索到的数值通过 G5',
        res4.checked.get('G5_numbers_traceable') is True)

    # ② 不传 trace 时，同一个数值应被判为不可溯源（证明扩展确实起作用）
    res5 = g.check(p_legal, ctx, resolver=SC.resolve_citation)
    chk('A4 不传 trace 时该数值被拒（扩展确有作用）',
        res5.checked.get('G5_numbers_traceable') is False)

    # ③ 编造数值：即使传了 trace 也必须被拒
    p_fake = Proposal(
        actions={'Fat': 'report'}, source='llm',
        raw='脂肪含量 87.6543 g/100g 远低于下限',
        citations=[eid])
    res6 = g.check(p_fake, ctx, extra_numbers=T.trace_numbers(),
                   resolver=SC.resolve_citation)
    chk('A4 编造数值仍被 G5 拒绝',
        res6.checked.get('G5_numbers_traceable') is False
        and '87.6543' in ' '.join(res6.violations))

    # ================= 无对应语料时工具不开放 =================
    T_plain = Tools(ctx)
    chk('无语料时不含 search_standard',
        'search_standard' not in T_plain.registry())
    chk('无语料时不含 search_similar_cases',
        'search_similar_cases' not in T_plain.registry())

    # schema：取证工具的参数类型正确
    T_full = Tools(ctx, standard_corpus=SC, case_corpus=CC.for_fold(1),
                   fold_k=1)
    sch = {x['function']['name']: x['function']['parameters']
           for x in T_full.schema()}
    chk('schema 含 search_standard', 'search_standard' in sch)
    chk('schema：query 是自由文本（无 enum）',
        'enum' not in sch['search_standard']['properties']['query'])
    chk('schema：target 是枚举',
        sch['search_standard']['properties']['target'].get('enum') == TGT)

    # ================= 汇总 =================
    print('=' * 74)
    print('test_evidence_agent.py — 取证 Agent 验收')
    print('=' * 74)
    print(f'  通过 {ok} 项 ｜ 失败 {len(fail)}')
    for f in fail:
        print(f'    ❌ {f}')
    if not fail:
        print('  ✅ A1 调用可记录 ｜ A2 留出可强制 ｜ A3 引用可解析 ｜ A4 伪造可检出')
    return 0 if not fail else 1


if __name__ == '__main__':
    raise SystemExit(main())
