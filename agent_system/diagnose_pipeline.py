# -*- coding: utf-8 -*-
"""diagnose_pipeline.py — 把三路诊断串成一次完整会话（第 6 步 / C 的前置）

## 流程
    触发判定 → 三路诊断（各写自己的发现到黑板）
             → S1 合议（规则）→ K1 批评（规则 + 可选语义）
             → 排查建议（LLM，带数字门控）
             → 返回可交给 Reporter.build(diagnosis=...) 的结构

## 硬约束（M3 的结构性保证）
    本模块**不导入**任何决策模块，也不返回任何动作字段。
    它只接收"已经算好的数值"，产出诊断文本与结构。
    ⇒ 调用方在结构上无法用诊断结果去改处置动作。

## 优雅降级
    D1 需要原始视图；D2 需要参考法 TS；D3 需要逐分支预测。
    缺哪个就跳过哪个，其余照常 —— 三路不必齐全。

## 触发条件
    由 `diagnosis.should_diagnose` 判定（五条确定性判据）。
    触发为假时返回 ran=[] 的空结果，不消耗 LLM 调用。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from blackboard import Blackboard
from diagnosis import DiagnosisSession, should_diagnose
from critic_agent import CriticAgent
from summary_agent import SummaryAgent


def _d1_role(*, X_views, reference, agent):
    """D1 异常归因：生成一个写黑板的可调用对象。"""
    def run(bb, ctx):
        out = agent.diagnose(X_views, bb=bb, reference=reference,
                             verbose=False)
        ctx['d1'] = out
    return run


def _d2_role(*, checker, yhat_map, sigma_map, ash, ref_center, ref_scale):
    """D2 跨目标一致性：用参考法回验（需独立测得的 TS）。"""
    def run(bb, ctx):
        out = checker.check(yhat_map, sigma_map, ref_center=ref_center,
                            ref_scale=ref_scale, ash=ash)
        ctx['d2'] = out
        z = out.get('z_residual')
        crit = out.get('criterion') or ''
        bb.post('D2_cross_target', 'hypothesis',
                f'闭合一致性检验：{"超阈" if out.get("large") else "未超阈"}'
                f'（{crit}）',
                evidence=(f'residual={out.get("residual")}',
                          f'z={z}'),
                confidence=0.7 if out.get('large') else 0.4,
                quote=f'fault=closure_mismatch')
    return run


def _d3_role(*, attributor, preds, branch_rmse):
    """D3 分支分歧归因。"""
    def run(bb, ctx):
        out = attributor.attribute(preds, branch_rmse=branch_rmse)
        ctx['d3'] = out
        top = (out.get('suspects') or [{}])[0]
        bb.post('D3_divergence', 'hypothesis',
                f'分支分歧 σ={out.get("sigma")}，'
                f'最可疑分支 {top.get("branch")}',
                evidence=tuple(top.get('evidence') or ()) or
                (f'sigma={out.get("sigma")}',),
                confidence=0.7 if out.get('large') else 0.4,
                quote=f'fault=branch_outlier')
    return run


def run_diagnosis(*, sample_id: str,
                  X_views=None, reference=None, anomaly_agent=None,
                  ts_reference: Optional[float] = None,
                  ref_ts_sigma: float = 0.06,
                  cross_checker=None, yhat_map=None, sigma_map=None,
                  ash: float = 0.0,
                  ref_center=None, ref_scale=None,
                  branch_preds=None, branch_rmse=None,
                  attributor=None,
                  advice_agent=None, use_llm_critic: bool = False,
                  trigger_kwargs: Optional[Dict] = None) -> Dict[str, Any]:
    """跑一次完整诊断。返回可直接喂给 Reporter.build(diagnosis=...) 的结构。

    ⚠️ 返回值**不含**任何动作字段（M3）。
    """
    trig = should_diagnose(**(trigger_kwargs or {}))
    base = {'case_id': str(sample_id), 'triggered': bool(trig.fired),
            'reasons': list(trig.reasons), 'diagnosis': None,
            'session': None}
    if not trig.fired:
        return base

    sess = DiagnosisSession(str(sample_id), trig)
    ctx: Dict[str, Any] = {}
    roles = {}

    if X_views is not None and anomaly_agent is not None:
        roles['D1_anomaly'] = _d1_role(X_views=X_views,
                                       reference=reference,
                                       agent=anomaly_agent)
    if (cross_checker is not None and yhat_map is not None
            and sigma_map is not None and ts_reference is not None):
        # ⭐ 用参考法值替换 TS：必须**写进 yhat_map**，
        #    否则 residual() 里 TS 项会被跳过，残差退化成组分和
        ym = dict(yhat_map)
        sm = dict(sigma_map)
        ym['TS'] = float(ts_reference)
        sm['TS'] = float(ref_ts_sigma)
        roles['D2_cross_target'] = _d2_role(
            checker=cross_checker, yhat_map=ym, sigma_map=sm, ash=ash,
            ref_center=ref_center, ref_scale=ref_scale)
    if attributor is not None and branch_preds is not None:
        roles['D3_divergence'] = _d3_role(attributor=attributor,
                                          preds=branch_preds,
                                          branch_rmse=branch_rmse)

    if not roles:
        base['reasons'] = list(base['reasons']) + ['no_role_available']
        return base

    sess.run(roles, ctx=ctx)
    res = sess.finish()

    # ---- S1 合议 ----
    sa = SummaryAgent()
    summary = sa.consolidate(sess.bb)
    narr = sa.narrate(summary, sess.bb)

    # ---- K1 批评 ----
    ka = CriticAgent(use_llm=use_llm_critic)
    crit = ka.critique(summary, sess.bb)
    for o in crit.objections:
        try:
            sess.bb.post('K1_critic', 'objection',
                         f'[{o.level}] {o.code}：{o.detail}'[:240],
                         evidence=(o.code,), confidence=0.8)
        except Exception:                        # noqa: BLE001
            pass

    # ---- 排查建议 ----
    att = {'fault': summary.conclusion,
           'reason': f'合议一致度 {summary.agreement:.0%}',
           'evidence': []}
    for e in sess.bb.entries():
        att['evidence'] += list(e.get('evidence') or [])
    advice = ({'steps': [], 'urgency': 'routine', 'rationale': '',
               'source': 'none'} if advice_agent is None
              else advice_agent.advise(att, evidence=att['evidence']))

    # ---- 汇总成报告可用结构 ----
    ev_nums = set()
    import re as _re
    for e in att['evidence']:
        for tok in _re.findall(r'-?\d+(?:\.\d+)?', str(e)):
            ev_nums.add(tok)
    diag = {
        'conclusion': summary.conclusion,
        'confidence': summary.confidence,
        'agreement': summary.agreement,
        'consensus': summary.consensus,
        'conflict': summary.conflict,
        'n_entries': len(sess.bb),
        'advice': {'steps': list(advice.get('steps') or []),
                   'source': advice.get('source', 'none'),
                   'urgency': advice.get('urgency', 'routine'),
                   'rationale': advice.get('rationale', '')},
        'evidence_numbers': sorted(ev_nums),
        'critiques': [f'{o.code}' for o in crit.objections],
    }
    base['diagnosis'] = diag
    base['session'] = {
        'ran': res.ran, 'failed': res.failed,
        'narrative': narr.get('narrative', ''),
        'narrative_source': narr.get('source'),
        'critique_verdict': crit.verdict,
        'advice_source': advice.get('source'),
        'elapsed': res.elapsed,
        'banned': {'decision': '诊断不产出任何动作字段'},
    }
    return base


# ======================================================================
# 自测（不需要密钥、不需要真实数据）
# ======================================================================

def _self_test() -> int:
    ok, fail = 0, []

    def chk(name, cond):
        nonlocal ok
        if cond:
            ok += 1
        else:
            fail.append(name)

    # ① 未触发时直接返回，不建会话
    r0 = run_diagnosis(sample_id='S1')
    chk('未触发时不跑', r0['triggered'] is False
        and r0['diagnosis'] is None and r0['session'] is None)

    # ② 触发但无任何角色 ⇒ 报 no_role_available
    r1 = run_diagnosis(sample_id='S2', trigger_kwargs={'manual': True})
    chk('无角色时报告', 'no_role_available' in r1['reasons'])
    chk('无角色时无诊断块', r1['diagnosis'] is None)

    # ③ 只有 D3 可用（最简路径）
    import numpy as np
    from divergence import DivergenceAttributor
    BR = ['b1', 'CNN', 'soft15', 'soft40', 'group']
    preds = {b: 4.00 + 0.01 * i for i, b in enumerate(BR)}
    preds['group'] = 4.60
    r2 = run_diagnosis(sample_id='S3', trigger_kwargs={'manual': True},
                       attributor=DivergenceAttributor(BR, sigma_thr=0.05),
                       branch_preds=preds)
    chk('单路 D3 可跑', r2['diagnosis'] is not None)
    chk('D3 写入黑板', r2['diagnosis']['n_entries'] >= 1)
    chk('合议给出结论', r2['diagnosis']['conclusion'] != '')
    chk('M3 结构：结果无 decision 字段',
        'decision' not in r2['diagnosis']
        and 'decision' not in (r2['session'] or {}))
    chk('ran 含 D3', 'D3_divergence' in r2['session']['ran'])

    # ④ 缺参数的角色被跳过（D2 需要参考法 TS）
    from cross_target import CrossTargetChecker
    ck = CrossTargetChecker(['Fat', 'Prot', 'Lact', 'TS'])
    r3 = run_diagnosis(sample_id='S4', trigger_kwargs={'manual': True},
                       cross_checker=ck,
                       yhat_map={'Fat': 4.0, 'Prot': 3.5, 'Lact': 4.8,
                                 'TS': 13.0},
                       sigma_map={'Fat': 0.2, 'Prot': 0.07, 'Lact': 0.1},
                       ts_reference=None)      # 缺参考法值
    chk('缺参考法值时跳过 D2', r3['diagnosis'] is None)

    # ⑤ 有参考法值时 D2 可跑
    r4 = run_diagnosis(sample_id='S5', trigger_kwargs={'manual': True},
                       cross_checker=ck,
                       yhat_map={'Fat': 5.5, 'Prot': 3.5, 'Lact': 4.8,
                                 'TS': 13.0},
                       sigma_map={'Fat': 0.2, 'Prot': 0.07, 'Lact': 0.1},
                       ts_reference=13.0, ash=0.7)
    chk('有参考法值时 D2 可跑', r4['diagnosis'] is not None)
    chk('D2 写入黑板', r4['diagnosis']['n_entries'] >= 1)
    # ⭐ 回归测试：TS 参考值必须真的被减掉
    import re as _re
    ev = ' '.join(r4['diagnosis'].get('evidence_numbers') or [])
    _res = [e for e in (r4['diagnosis'].get('evidence_numbers') or [])]
    # r4 的输入：Fat 5.5 + Prot 3.5 + Lact 4.8 + ash 0.7 = 14.5，TS_ref 13.0
    # ⇒ 正确残差应为 +1.5（而不是 14.5）
    chk('D2 残差已减去 TS 参考值',
        any(abs(float(x) - 1.5) < 0.01 for x in _res
            if _re.fullmatch(r'-?\d+(?:\.\d+)?', str(x))))

    # ⑥ 建议层缺省时不崩
    chk('无建议 agent 时不崩',
        r4['diagnosis']['advice']['source'] in ('none', 'rule'))

    # ⑦ 证据数字被收集（供报告白名单）
    chk('证据数字已收集',
        isinstance(r4['diagnosis']['evidence_numbers'], list))

    # ⑧ 多路同时可用
    from a8_anomaly import AnomalyAgent
    n = 200
    rng = np.random.default_rng(0)
    base_x = np.sin(np.linspace(0, 3, n)) * 0.5 + 1.0
    Xv = {'v0': base_x + rng.normal(0, 0.01, n),
          'v1': base_x + rng.normal(0, 0.01, n),
          'v2': base_x + rng.normal(0, 0.01, n),
          'v3': base_x + rng.normal(0, 0.01, n)}
    r5 = run_diagnosis(sample_id='S6', trigger_kwargs={'manual': True},
                       X_views=Xv, anomaly_agent=AnomalyAgent(),
                       attributor=DivergenceAttributor(BR, sigma_thr=0.05),
                       branch_preds=preds)
    chk('两路并行可跑',
        r5['diagnosis'] is not None
        and len(r5['session']['ran']) >= 1)
    chk('多路时黑板条目更多', r5['diagnosis']['n_entries'] >= 2)

    # ⑨ 确定性（同输入同输出，无 LLM 时）
    a = run_diagnosis(sample_id='S7', trigger_kwargs={'manual': True},
                      attributor=DivergenceAttributor(BR, sigma_thr=0.05),
                      branch_preds=preds)
    b = run_diagnosis(sample_id='S7', trigger_kwargs={'manual': True},
                      attributor=DivergenceAttributor(BR, sigma_thr=0.05),
                      branch_preds=preds)
    chk('无 LLM 时结论确定',
        a['diagnosis']['conclusion'] == b['diagnosis']['conclusion'])

    print('=' * 74)
    print('diagnose_pipeline.py 自测')
    print('=' * 74)
    print(f'  通过 {ok} 项 ｜ 失败 {len(fail)}')
    for f in fail:
        print(f'    ❌ {f}')
    if not fail:
        print('  触发可选 ｜ 角色可缺 ｜ 无动作字段 ｜ 结论确定')
    return 0 if not fail else 1


if __name__ == '__main__':
    raise SystemExit(_self_test())
