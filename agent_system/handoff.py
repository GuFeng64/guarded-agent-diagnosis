# -*- coding: utf-8 -*-
"""handoff.py — 转参考法的结构化交接单（第 4 步）

## 依据
    AGENT_CHARTER.md 7.2 ④：缺口 G-E（"转参考法"只有三个字，下游无法执行）

## 交接单要回答下游的四个问题
    ① 哪一份样品、哪个成分     —— 定位
    ② 为什么近红外报不了        —— 原因（必须可追溯到具体指标或检查项）
    ③ 建议用什么方法            —— 方法
    ④ 有多急                    —— 优先级

## 硬约束
    D2 原因可追溯：每条原因都对应一个具体的检查项或指标，不得是笼统说法
    D3 不引入新数字：交接单里所有数字都必须来自报告白名单
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

#: 成分 → 建议的参考方法（按成分特化）
SUGGESTED_METHOD: Dict[str, str] = {
    'Fat': '罗兹-哥特里法或盖勃法测定脂肪（化学参考法）',
    'Prot': '凯氏定氮法测定蛋白质（化学参考法）',
    'Lact': '酶法或高效液相色谱法测定乳糖（近红外对该成分精度不足）',
    'TS': '干燥法测定总固形物（化学参考法）',
    'Urea': '酶法或比色法测定尿素（近红外对该成分精度不足）',
    'Casein': '等电点沉淀法测定酪蛋白（化学参考法）',
    'MUN': '酶法测定乳尿素氮（近红外对该成分精度不足）',
}

#: 原因代码 → 可读说明模板
REASON_TEXT: Dict[str, str] = {
    'not_reportable_by_rpd': '该成分的相对分析误差未达到可报告等级（RPD={rpd:.2f}）',
    'degraded_batch': '本批次存在模型分支缺失（缺失：{missing}）',
    'wide_interval': '预测区间宽度 {width:.4f} 超过该成分分档阈值间距的一半',
    'compliance_ambiguous': '预测区间跨越合规限值 {limit}，无法判定是否合格',
    'agent_selected': '决策环节判定该成分应转化学参考法',
}

#: 优先级排序
PRIORITY_ORDER = ('high', 'medium', 'low')


@dataclass
class Handoff:
    sample_id: str
    target: str
    value: float
    lo: float
    hi: float
    reasons: List[str] = field(default_factory=list)
    reason_texts: List[str] = field(default_factory=list)
    suggested_method: str = ''
    priority: str = 'low'
    evidence: Dict = field(default_factory=dict)
    citations: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict:
        return {'sample_id': self.sample_id, 'target': self.target,
                'value': round(self.value, 4),
                'lo': round(self.lo, 4), 'hi': round(self.hi, 4),
                'reasons': list(self.reasons),
                'reason_texts': list(self.reason_texts),
                'suggested_method': self.suggested_method,
                'priority': self.priority,
                'evidence': dict(self.evidence),
                'citations': list(self.citations)}

    # ---------- 自证数字（D3）----------
    def allowed_numbers(self) -> set:
        """本交接单自身允许出现的数值集合（含 evidence 里的全部数值）。

        ⭐ 交接单是独立交付物：它必须自证，而不是依赖报告的白名单。
           原因：报告白名单只收可报告成分的数值，而交接单恰好主要处理
           不可报告成分（其 RPD 等数值不在报告白名单内）。
        """
        allow = set()

        def add(v):
            if v is None:
                return
            try:
                f = float(v)
            except Exception:
                return
            if not np.isfinite(f):
                return
            for nd in (0, 1, 2, 3, 4):
                allow.add(f'{f:.{nd}f}')

        add(self.value)
        add(self.lo)
        add(self.hi)
        for v in (self.evidence or {}).values():
            if isinstance(v, (list, tuple)):
                for x in v:
                    add(x)
            else:
                add(v)
        return allow

    def verify_numbers(self) -> List[str]:
        """检查 reason_texts 与 suggested_method 里的数字是否都能自证。

        返回不可自证的数值列表（空表示通过）。
        """
        import re as _re
        allow = self.allowed_numbers()
        txt = ' '.join(list(self.reason_texts) + [self.suggested_method])
        bad: List[str] = []
        for tok in _re.findall(r'-?\d+\.?\d*', txt):
            t = tok.rstrip('.')
            if not t:
                continue
            if t in allow:
                continue
            try:
                v = float(t)
            except ValueError:
                continue
            # 小整数（0–9）作序数，豁免（与报告校验一致）
            if t == str(int(v)) and abs(v) <= 9:
                continue
            bad.append(tok)
        return bad

    def render(self) -> str:
        """一行可读文本（数值与字段一一对应，不新增数字）。"""
        return (f'[{self.priority}] {self.sample_id} · {self.target} · '
                f'预测 {self.value:.4f}（区间 {self.lo:.4f}–{self.hi:.4f}）'
                f' ｜ 原因：' + '；'.join(self.reason_texts) +
                f' ｜ 建议方法：{self.suggested_method}')


def _interval_width_ratio(width: float, grade_thr: Sequence[float]) -> float:
    """区间宽度相对分档阈值最小间距的比值（无阈值时返回 0）。"""
    thr = sorted(float(x) for x in (grade_thr or ()))
    if len(thr) < 2:
        return 0.0
    gaps = [thr[i + 1] - thr[i] for i in range(len(thr) - 1)]
    g = min(gaps)
    return 0.0 if g <= 0 else float(width) / g


def build_handoffs(sample_id: str, targets: Sequence[str],
                   yhat_row: Sequence[float], lo_row: Sequence[float],
                   hi_row: Sequence[float], grades: Dict[str, Dict],
                   decision: str,
                   actions: Optional[Dict[str, str]] = None,
                   grade_thr: Optional[Dict[str, Sequence[float]]] = None,
                   compliance: Optional[Dict[str, Optional[float]]] = None,
                   degraded: bool = False,
                   missing: Optional[Sequence[str]] = None,
                   reportable: Sequence[str] = ('Fat', 'Prot', 'TS'),
                   citations: Optional[Sequence[str]] = None
                   ) -> List[Handoff]:
    """为所有需要转参考法的成分生成交接单。

    `actions` 若提供，则以其为准（逐成分动作）；
    否则按"是否可报告"推断：不可报告 ⇒ 转参考法。
    """
    grade_thr = grade_thr or {}
    compliance = compliance or {}
    rep = set(reportable)
    out: List[Handoff] = []
    for ti, t in enumerate(targets):
        act = (actions.get(t) if actions else
               ('reference' if t not in rep else 'report'))
        if act != 'reference':
            continue
        g = grades.get(t, {}) or {}
        v = float(yhat_row[ti])
        lo, hi = float(lo_row[ti]), float(hi_row[ti])
        w = hi - lo
        reasons: List[str] = []
        texts: List[str] = []
        rpd = g.get('rpd')

        # ① 精度不足
        if not g.get('reportable', False):
            reasons.append('not_reportable_by_rpd')
            texts.append(REASON_TEXT['not_reportable_by_rpd'].format(
                rpd=float(rpd) if rpd is not None and np.isfinite(rpd) else
                float('nan')))

        # ② 退化
        if degraded:
            reasons.append('degraded_batch')
            texts.append(REASON_TEXT['degraded_batch'].format(
                missing=', '.join(missing or []) or '未知'))

        # ③ 区间过宽（相对分档阈值间距）
        ratio = _interval_width_ratio(w, grade_thr.get(t) or ())
        if ratio > 0.5:
            reasons.append('wide_interval')
            texts.append(REASON_TEXT['wide_interval'].format(width=w))

        # ④ 合规判定模糊
        lim = compliance.get(t)
        if lim is not None and lo < float(lim) <= hi:
            reasons.append('compliance_ambiguous')
            texts.append(REASON_TEXT['compliance_ambiguous'].format(
                limit=lim))

        # ⑤ 决策环节指定
        if not reasons:
            reasons.append('agent_selected')
            texts.append(REASON_TEXT['agent_selected'])

        # 优先级
        if 'compliance_ambiguous' in reasons:
            pri = 'high'
        elif t in rep:
            pri = 'medium'
        else:
            pri = 'low'

        out.append(Handoff(
            sample_id=str(sample_id), target=t, value=v, lo=lo, hi=hi,
            reasons=reasons, reason_texts=texts,
            suggested_method=SUGGESTED_METHOD.get(t, '按实验室标准方法测定'),
            priority=pri,
            evidence={'rpd': (float(rpd) if rpd is not None
                              and np.isfinite(rpd) else None),
                      'r2': (float(g['r2']) if g.get('r2') is not None
                             and np.isfinite(float(g.get('r2', np.nan)))
                             else None),
                      'width': round(w, 4),
                      'width_ratio': round(ratio, 4),
                      'grade_code': g.get('code'),
                      'degraded': bool(degraded),
                      'missing': list(missing or [])},
            citations=list(citations or [])))
    return out


def sort_handoffs(hs: Sequence[Handoff]) -> List[Handoff]:
    """按优先级（高→低）、再按成分名排序。"""
    return sorted(hs, key=lambda h: (PRIORITY_ORDER.index(h.priority),
                                     h.target))


def summary(handoffs: Sequence[Handoff]) -> Dict:
    by_p: Dict[str, int] = {p: 0 for p in PRIORITY_ORDER}
    by_t: Dict[str, int] = {}
    for h in handoffs:
        by_p[h.priority] = by_p.get(h.priority, 0) + 1
        by_t[h.target] = by_t.get(h.target, 0) + 1
    return {'n': len(handoffs), 'by_priority': by_p, 'by_target': by_t}


# ======================================================================
# 自测
# ======================================================================

def _self_test() -> int:
    ok, fail = 0, []

    def chk(name, cond):
        nonlocal ok
        if cond:
            ok += 1
        else:
            fail.append(name)

    T = ['Fat', 'Prot', 'Lact', 'TS', 'Urea']
    REP = ['Fat', 'Prot', 'TS']
    yhat = [4.10, 3.40, 4.75, 13.85, 28.0]
    lo = [3.90, 3.30, 4.60, 13.60, 25.0]
    hi = [4.30, 3.50, 4.90, 14.10, 31.0]
    grades = {
        'Fat': {'code': 'report', 'reportable': True, 'rpd': 5.25, 'r2': 0.96},
        'Prot': {'code': 'report', 'reportable': True, 'rpd': 6.13, 'r2': 0.97},
        'Lact': {'code': 'reject', 'reportable': False, 'rpd': 1.59,
                 'r2': 0.60},
        'TS': {'code': 'report', 'reportable': True, 'rpd': 5.81, 'r2': 0.97},
        'Urea': {'code': 'reject', 'reportable': False, 'rpd': 1.07,
                 'r2': 0.13},
    }
    thr = {'Fat': (4.0, 4.5, 5.0), 'Prot': (3.4, 3.7, 4.0),
           'TS': (13.5, 14.5, 15.5)}
    comp = {'Fat': 3.1, 'Prot': 2.9, 'TS': None, 'Lact': None, 'Urea': None}

    # ① 只有不可报告成分生成交接单
    hs = build_handoffs('S000', T, yhat, lo, hi, grades, 'report',
                        grade_thr=thr, compliance=comp, reportable=REP)
    chk('只为转参考法的成分生成', {h.target for h in hs} == {'Lact', 'Urea'})
    chk('数量正确', len(hs) == 2)

    # ② 原因可追溯（D2）
    chk('不可报告成分标注 rpd 原因',
        all('not_reportable_by_rpd' in h.reasons for h in hs))
    chk('原因文本含具体数值',
        all(any(ch.isdigit() for ch in t) for h in hs
            for t in h.reason_texts))

    # ③ 优先级
    lac = [h for h in hs if h.target == 'Lact'][0]
    chk('固有不可报告 ⇒ low', lac.priority == 'low')

    # ④ 合规模糊 ⇒ high
    yhat2 = list(yhat); lo2 = list(lo); hi2 = list(hi)
    yhat2[0] = 3.10; lo2[0] = 2.95; hi2[0] = 3.25   # 跨 3.1 限值
    hs2 = build_handoffs('S001', T, yhat2, lo2, hi2, grades, 'retest',
                         actions={'Fat': 'reference', 'Lact': 'reference',
                                  'Urea': 'reference'},
                         grade_thr=thr, compliance=comp, reportable=REP)
    fat = [h for h in hs2 if h.target == 'Fat'][0]
    chk('跨合规限值 ⇒ high', fat.priority == 'high')
    chk('跨限值原因存在', 'compliance_ambiguous' in fat.reasons)

    # ⑤ 退化
    hs3 = build_handoffs('S002', T, yhat, lo, hi, grades, 'report',
                         grade_thr=thr, compliance=comp,
                         degraded=True, missing=['b8'], reportable=REP)
    chk('退化时附加原因',
        all('degraded_batch' in h.reasons for h in hs3))
    chk('退化原因含缺失分支名',
        all('b8' in t for h in hs3 for t in h.reason_texts
            if '缺失' in t))

    # ⑥ 区间过宽
    hi4 = list(hi); lo4 = list(lo)
    lo4[3], hi4[3] = 12.0, 16.0     # TS 宽度 4.0，阈值间距 1.0 ⇒ ratio 4
    hs4 = build_handoffs('S003', T, lo4 and yhat, lo4, hi4, grades, 'retest',
                         actions={'TS': 'reference'}, grade_thr=thr,
                         compliance=comp, reportable=REP)
    ts = [h for h in hs4 if h.target == 'TS'][0]
    chk('区间过宽被识别', 'wide_interval' in ts.reasons)

    # ⑦ 字段完整（D1）
    KEYS = {'sample_id', 'target', 'value', 'lo', 'hi', 'reasons',
            'reason_texts', 'suggested_method', 'priority', 'evidence',
            'citations'}
    chk('交接单字段完整（D1）', all(set(h.as_dict()) == KEYS for h in hs))
    chk('每个成分都有建议方法',
        all(h.suggested_method for h in hs))

    # ⑧ 排序与汇总
    srt = sort_handoffs(hs2)
    chk('按优先级排序', [h.priority for h in srt] ==
        sorted([h.priority for h in srt],
               key=lambda p: PRIORITY_ORDER.index(p)))
    sm = summary(hs2)
    chk('汇总数量一致', sm['n'] == len(hs2))

    # ⑨ 渲染文本含全部关键字段
    txt = srt[0].render()
    chk('渲染含优先级', srt[0].priority in txt)
    chk('渲染含样本与成分',
        srt[0].sample_id in txt and srt[0].target in txt)

    # ⑩ 引用可传入
    hs5 = build_handoffs('S004', T, yhat, lo, hi, grades, 'report',
                         actions={'Lact': 'reference'}, grade_thr=thr,
                         compliance=comp, reportable=REP,
                         citations=['GB19645-fat-limit'])
    chk('引用被带入', hs5[0].citations == ['GB19645-fat-limit'])

    # ⑪ 自证数字（D3）：正常交接单应通过
    chk('D3 正常交接单数字可自证',
        all(not h.verify_numbers() for h in hs))
    chk('D3 自证集合含 rpd 数值',
        any('1.59' in h.allowed_numbers() for h in hs
            if h.target == 'Lact'))

    # ⑫ 阴性对照：注入编造数值必须被检出
    h_bad = hs[0]
    h_bad.reason_texts = list(h_bad.reason_texts) + ['另有偏差 87.6543']
    chk('D3 阴性对照：编造数值被检出', '87.6543' in h_bad.verify_numbers())

    # ⑬ evidence 键集合固定
    EK = {'rpd', 'r2', 'width', 'width_ratio', 'grade_code', 'degraded',
          'missing'}
    chk('evidence 键集合固定', all(set(h.evidence) == EK for h in hs))

    print('=' * 72)
    print('handoff.py 自测')
    print('=' * 72)
    print(f'  通过 {ok} 项 ｜ 失败 {len(fail)}')
    for f in fail:
        print(f'    ❌ {f}')
    if not fail:
        print('  字段完整 ｜ 原因可追溯 ｜ 优先级与建议方法 ｜ 引用可携带')
    return 0 if not fail else 1


if __name__ == '__main__':
    raise SystemExit(_self_test())
