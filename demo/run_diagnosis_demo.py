# -*- coding: utf-8 -*-
"""demo/run_diagnosis_demo.py — **诊断层多角色协作演示**（无需 API 密钥）

## 演示什么
    决策层回答"怎么办"；诊断层回答"为什么"。
    本脚本用合成光谱与合成分支预测，把诊断层完整跑一遍：

        D1 异常归因：六个只读工具 + 同视图跨样品参照分布
        D2 一致性  ：数据调和 + 全局卡方检验
        D3 分歧归因：留一法稳健偏差，定位离群分支
        黑板       ：三路各自写入，只追加、不可修改
        S1 合议    ：加权投票，一致度不足时报"分歧"
        K1 批评    ：六类结构检查（含"投票须能由黑板重算"）
        建议生成   ：语言模型不可用时回退规则模板

## 三个要看的点
    ① 三路角色**互不调用**，只共享只追加的黑板
    ② 三路结论不一致时，合议**如实报分歧**，不硬凑结论
    ③ 诊断**不改变处置动作** —— 脚本末尾会真做一次断言

## 用法
    python demo/run_diagnosis_demo.py

    # 有 API 密钥时，D1 与建议生成会调用模型；无密钥则走规则回退，
    # 两条路径都会跑完，结果都能复现。
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'agent_system'))

from agent_system.blackboard import Blackboard, BlackboardError   # noqa: E402
from agent_system.critic_agent import CriticAgent                # noqa: E402
from agent_system.cross_target import CrossTargetChecker         # noqa: E402
from agent_system.diagnose_pipeline import run_diagnosis         # noqa: E402
from agent_system.divergence import DivergenceAttributor          # noqa: E402
from agent_system.summary_agent import SummaryAgent              # noqa: E402
from agent_system.diagnosis import should_diagnose               # noqa: E402

try:
    from agent_system.spectral_diag import (ReferenceProfile,
                                            all_features)
    from agent_system.a8_anomaly import AnomalyAgent
    from agent_system.a9_advice import AdviceAgent
    _HAS_D1 = True
except Exception:                                                # noqa: BLE001
    _HAS_D1 = False

LINE = '-' * 78


def hr(title):
    print()
    print(LINE)
    print(title)
    print(LINE)


def build_spectra(seed=7):
    """造四个通道的光谱：三路干净，第四路注入尖峰。"""
    rng = np.random.default_rng(seed)
    n = 200
    base = np.sin(np.linspace(0, 3, n)) * 0.5 + 1.0
    clean = base + rng.normal(0, 0.01, n)
    views = {f'ch{k}': (clean + rng.normal(0, 0.01, n)).copy()
             for k in range(4)}
    # 第四路：注入三个尖峰
    for p in (40, 41, 42):
        views['ch3'][p] += 3.0
    return views


def build_reference(seed=11):
    """造参照样本：40 个干净样品，用于"同通道跨样品"参照分布。"""
    rng = np.random.default_rng(seed)
    n = 200
    base = np.sin(np.linspace(0, 3, n)) * 0.5 + 1.0
    out = []
    for _ in range(40):
        out.append({f'ch{k}': base + rng.normal(0, 0.01, n)
                    for k in range(4)})
    return out


def main():
    print()
    print('=' * 78)
    print('诊断层演示：多角色协作（黑板 + 三路 + 合议 + 批评 + 建议）')
    print('=' * 78)
    print(f'  API 密钥：{"有" if os.environ.get("LLM_API_KEY") else "无（走规则回退，结果可复现）"}')

    # ============ 一、黑板 ============
    hr('一、黑板：只追加，不可修改')
    bb = Blackboard('DEMO-01')
    bb.post('D1_anomaly', 'hypothesis', 'ch3 通道有孤立尖峰',
            evidence=('spike_index=4.4',), confidence=0.8,
            quote='fault=spike')
    bb.post('D3_divergence', 'hypothesis', '分支 group 离群',
            evidence=('robust_dev=+12.3',), confidence=0.6,
            quote='fault=branch_outlier')
    print(f'  已写入 {len(bb)} 条')
    for e in bb.entries():
        print(f'    [{e["seq"]}] {e["agent"]:16} {e["claim"]}')
    print()
    print('  尝试修改已写入的条目：')
    try:
        bb.entries()[0]['claim'] = '改掉'
        print('    ⚠️ 快照被修改（不影响黑板本体）')
    except Exception as e:                                   # noqa: BLE001
        print(f'    {type(e).__name__}')
    print(f'  黑板内仍是：{bb.entries()[0]["claim"]}')
    print('  尝试写入未注册的来源：')
    try:
        bb.post('SOMEONE', 'hypothesis', 'x')
        print('    ⚠️ 竟然写进去了')
    except BlackboardError as e:
        print(f'    ✅ 拒绝：{e}')

    # ============ 二、触发条件 ============
    hr('二、触发条件：五条确定性判据')
    cases = [
        ('全部正常', {}),
        ('采集需重拍', {'a1_reshoot': True}),
        ('适用域越界', {'ad_worst': 'extrapolation'}),
        ('闭合残差超阈', {'closure_residual': 0.9, 'closure_thr': 0.5}),
        ('分歧在批内前 10%', {'sigma_rank_frac': 0.95}),
        ('人工请求', {'manual': True}),
    ]
    for tag, kw in cases:
        t = should_diagnose(**kw)
        mark = '触发' if t.fired else '不触发'
        print(f'  {tag:18} {mark:6} ｜ 理由 {t.reasons}')

    # ============ 三、三路诊断 ============
    hr('三、三路诊断：互不调用，各写自己的发现')
    views = build_spectra()

    # D1：光谱归因（需要参照分布）
    if _HAS_D1:
        ref = ReferenceProfile.fit(build_reference())
        feats = all_features(views)
        dev = ref.deviation(feats)
        for f, d in zip(feats, dev):
            f['ref_z'] = d['z']
            f['ref_max_abs_z'] = d['max_abs_z']
        ag1 = AnomalyAgent()
        d1 = ag1.rule_diagnose(feats)
        print(f'  D1 异常归因（规则）：{d1["fault"]}')
        for ev in (d1.get('evidence') or [])[:2]:
            print(f'      证据：{ev}')
        # 各通道的参照偏差
        print('      各通道最大偏差：' +
              ' ｜ '.join(f'{d["view"]}={d["max_abs_z"]:.1f}'
                          for d in dev))
    else:
        d1 = {'fault': 'unknown'}
        print('  D1 跳过（模块不可用）')

    # D2：一致性（需要独立参考测量）
    T = ['Fat', 'Prot', 'Lact', 'TS']
    ck = CrossTargetChecker(T, z_thr=3.0)
    ck.fit_reference([0.01 * np.sin(i) for i in range(50)])
    d2 = ck.check({'Fat': 5.5, 'Prot': 3.5, 'Lact': 4.8, 'TS': 13.0},
                  {'Fat': 0.2, 'Prot': 0.07, 'Lact': 0.1, 'TS': 0.06},
                  ash=0.7)
    print(f'  D2 一致性：残差 {d2["residual"]} ｜ z={d2["z_residual"]}'
          f' ｜ {"超阈" if d2["large"] else "未超阈"}')
    print(f'      判据：{d2["criterion"]}')

    # D3：分歧归因（五个分支，其中一个偏移）
    BR = ['b1', 'CNN', 'soft15', 'soft40', 'group']
    preds = {b: 4.00 + 0.01 * i for i, b in enumerate(BR)}
    preds['group'] = 4.60
    da = DivergenceAttributor(BR, sigma_thr=0.05)
    d3 = da.attribute(preds)
    print(f'  D3 分歧归因：σ={d3["sigma"]:.3f} ｜ 最可疑 '
          f'{d3["suspects"][0]["branch"]}（偏差 '
          f'{d3["suspects"][0]["deviation"]:+.1f}）')

    # ============ 四、合议与批评 ============
    hr('四、合议：一致度不足时报"分歧"')
    bb2 = Blackboard('DEMO-02')
    bb2.post('D1_anomaly', 'verdict', f'尖峰：{d1.get("fault")}',
             evidence=('spike_index=4.4',), confidence=0.8,
             quote='fault=spike')
    bb2.post('D2_cross_target', 'hypothesis',
             f'闭合一致性：{"超阈" if d2["large"] else "未超阈"}',
             evidence=(f'z={d2["z_residual"]}',), confidence=0.5,
             quote='fault=closure_mismatch')
    bb2.post('D3_divergence', 'hypothesis',
             f'分支离群：{d3["suspects"][0]["branch"]}',
             evidence=(f'sigma={d3["sigma"]:.3f}',), confidence=0.6,
             quote='fault=branch_outlier')
    sa = SummaryAgent()
    summ = sa.consolidate(bb2)
    print(f'  三路投票：{summ.votes}')
    print(f'  结论 {summ.conclusion} ｜ 置信度 {summ.confidence:.2f}'
          f' ｜ 一致度 {summ.agreement:.0%}'
          f' ｜ {"一致" if summ.consensus else "分歧"}')
    if summ.conflict:
        print(f'  冲突：{summ.conflict}')
    print(f'  叙述（{sa.narrate(summ, bb2)["source"]}）：'
          f'{sa.narrate(summ, bb2)["narrative"]}')

    hr('五、批评：六类结构检查')
    ka = CriticAgent(use_llm=False)
    c = ka.critique(summ, bb2)
    print(f'  正常结论 ⇒ {c.verdict}'
          f'{"" if not c.objections else " ｜ " + str([o.code for o in c.objections])}')

    # 伪造一个结论
    from agent_system.summary_agent import Summary
    fake = Summary('made_up_conclusion', 0.95, 1.0, True, {'spike': 9.9})
    cf = ka.critique(fake, bb2)
    print(f'  伪造结论 ⇒ {cf.verdict}')
    for o in cf.objections:
        print(f'      [{o.level}] {o.code}：{o.detail[:70]}')

    # ============ 六、编排：三路 → 合议 → 批评 → 建议 ============
    hr('六、完整编排（run_diagnosis）')
    advice_agent = AdviceAgent() if _HAS_D1 else None
    res = run_diagnosis(
        sample_id='DEMO-03',
        X_views=views if _HAS_D1 else None,
        reference=ref if _HAS_D1 else None,
        anomaly_agent=AnomalyAgent() if _HAS_D1 else None,
        cross_checker=ck,
        yhat_map={'Fat': 5.5, 'Prot': 3.5, 'Lact': 4.8},
        sigma_map={'Fat': 0.2, 'Prot': 0.07, 'Lact': 0.1},
        ts_reference=13.0, ash=0.7,
        attributor=da, branch_preds=preds,
        advice_agent=advice_agent,
        trigger_kwargs={'manual': True})
    sess = res['session'] or {}
    diag = res['diagnosis'] or {}
    print(f'  执行角色：{sess.get("ran")}')
    print(f'  失败角色：{sess.get("failed") or "无"}')
    print(f'  黑板条数：{diag.get("n_entries")}')
    print(f'  合议结论：{diag.get("conclusion")}'
          f' ｜ 一致度 {diag.get("agreement", 0):.0%}'
          f' ｜ {"一致" if diag.get("consensus") else "分歧"}')
    print(f'  质检结论：{sess.get("critique_verdict")}')
    print(f'  建议来源：{diag.get("advice", {}).get("source")}'
          f' ｜ 紧迫度 {diag.get("advice", {}).get("urgency")}')
    for k, st in enumerate(diag.get('advice', {}).get('steps') or [], 1):
        print(f'      {k}. {st}')

    # ============ 七、断言：诊断不改变处置动作 ============
    hr('七、断言：诊断不改变处置动作')
    # ① 结构：诊断结果里没有动作字段
    has_dec = ('decision' in diag) or ('decision' in sess)
    print(f'  诊断结果含 decision 字段：{"❌ 有" if has_dec else "✅ 无"}')
    # ② 行为：同一份输入，诊断前后规划结果一致
    from agent_system.agents.a5_route import Router
    Z = np.load(os.path.join(ROOT, 'demo', 'demo_inputs.npz')) \
        if os.path.isfile(os.path.join(ROOT, 'demo', 'demo_inputs.npz')) \
        else None
    rng = np.random.default_rng(3)
    yh = rng.uniform(3.5, 5.5, size=(40, 3))
    sg = rng.uniform(0.05, 0.4, size=(40, 3))
    qq = np.array([0.31, 0.11, 0.36])
    R = Router(['Fat', 'Prot', 'TS'], reportable=['Fat', 'Prot', 'TS'])
    p1 = R.plan(yh, sg, qq, 0.2, policy='expected_loss')
    _ = run_diagnosis(sample_id='DEMO-04',
                      cross_checker=ck,
                      yhat_map={'Fat': 5.5, 'Prot': 3.5, 'Lact': 4.8},
                      sigma_map={'Fat': 0.2, 'Prot': 0.07, 'Lact': 0.1},
                      ts_reference=13.0, ash=0.7,
                      attributor=da, branch_preds=preds,
                      trigger_kwargs={'manual': True})
    p2 = R.plan(yh, sg, qq, 0.2, policy='expected_loss')
    same = np.array_equal(np.asarray(p1['decision'], dtype=object),
                          np.asarray(p2['decision'], dtype=object))
    print(f'  诊断前后处置动作逐元素相同：{"✅ 是" if same else "❌ 否"}')
    print(f'  复测数：{int((p1["decision"] == "retest").sum())} vs '
          f'{int((p2["decision"] == "retest").sum())}')

    print()
    print('=' * 78)
    print('完成。三路互不调用、只共享只追加的黑板；')
    print('结论不一致时如实报分歧；诊断不参与动作选择。')
    print('=' * 78)


if __name__ == '__main__':
    main()
