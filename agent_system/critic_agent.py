# -*- coding: utf-8 -*-
"""critic_agent.py — K1 批评：质疑合议结论有无依据

## 任务性质（M7）
    开放任务的正确性无法用规则裁定 ⇒ 需要批评者。
    但**"每条主张是否都有证据支撑"是结构性检查，可以用规则做**。

## 两层检查
    ① 结构层（规则）：
        · 结论是否来自投票（不在投票里 ⇒ 凭空结论）
        · 是否有无证据的发现被采纳
        · 一致度是否被夸大（冲突却报一致）
        · 证据是否全是空串/占位
    ② 语义层（LLM）：
        · 证据与主张之间是否有合理的推理关系
        · 是否遗漏了黑板上不利于该结论的发现

## 输出
    objection 列表（每条带层级与依据）+ verdict（pass / challenge）
    **不改变结论**：批评只记录，由人工或下游决定是否采纳
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

DEFAULT_BASE = 'https://api.deepseek.com'
DEFAULT_MODEL = 'deepseek-chat'

#: 不允许出现在证据里的占位
PLACEHOLDERS = ('', 'none', 'null', 'n/a', 'na', 'tbd', '?', '-', '—', '无')


@dataclass
class Objection:
    level: str          # 'structure' | 'semantics'
    code: str
    detail: str

    def as_dict(self) -> Dict:
        return {'level': self.level, 'code': self.code,
                'detail': self.detail}


@dataclass
class Critique:
    verdict: str                        # 'pass' | 'challenge'
    objections: List[Objection] = field(default_factory=list)
    conclusion: str = ''
    source: str = 'rule'

    def as_dict(self) -> Dict:
        return {'verdict': self.verdict,
                'n_objections': len(self.objections),
                'objections': [o.as_dict() for o in self.objections],
                'conclusion': self.conclusion,
                'source': self.source}


class CriticAgent:
    """K1：批评合议结论。

    ## 用法
        ka = CriticAgent()
        c = ka.critique(summary, bb)      # 规则检查 + 可选 LLM 语义检查
        bb.post('K1_critic', 'objection', ...)   # 由调用方写黑板
    """

    def __init__(self, model: str = DEFAULT_MODEL,
                 base_url: str = DEFAULT_BASE, timeout: float = 45.0,
                 use_llm: bool = True):
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.use_llm = use_llm

    @property
    def available(self) -> bool:
        return bool(self.use_llm and os.environ.get('LLM_API_KEY'))

    # ---------------- 结构层（规则） ----------------
    @staticmethod
    def check_structure(summary, bb) -> List[Objection]:
        out: List[Objection] = []
        votes = getattr(summary, 'votes', {}) or {}
        concl = getattr(summary, 'conclusion', '')

        # ① 结论必须出现在投票里
        if concl and concl != 'undetermined' and concl not in votes:
            out.append(Objection('structure', 'conclusion_not_in_votes',
                                 f'结论 {concl!r} 不在投票集合 '
                                 f'{sorted(votes)} 内'))

        # ② undetermined 不能被当作结论
        if concl == 'undetermined' and getattr(summary, 'confidence', 0) > 0:
            out.append(Objection('structure', 'undetermined_has_confidence',
                                 'undetermined 却给出非零置信度'))

        # ③ 一致度与 consensus 要自洽
        agree = float(getattr(summary, 'agreement', 0.0) or 0.0)
        cons = bool(getattr(summary, 'consensus', False))
        from summary_agent import AGREE_THR
        if cons and agree < AGREE_THR:
            out.append(Objection('structure', 'overclaimed_consensus',
                                 f'报一致但一致度 {agree:.2f} < {AGREE_THR}'))
        if (not cons) and agree >= AGREE_THR:
            out.append(Objection('structure', 'underclaimed_consensus',
                                 f'报冲突但一致度 {agree:.2f} ≥ {AGREE_THR}'))

        # ④ 投票必须能由黑板重算出来（防伪造/篡改）
        try:
            from summary_agent import SummaryAgent as _SA
            recomputed = _SA.consolidate(bb)
            old_votes = {k: round(float(v), 6) for k, v in votes.items()}
            new_votes = {k: round(float(v), 6)
                         for k, v in (recomputed.votes or {}).items()}
            if old_votes != new_votes:
                out.append(Objection(
                    'structure', 'votes_inconsistent_with_bb',
                    f'投票与黑板重算结果不符：给定 {old_votes} ｜ '
                    f'重算 {new_votes}'))
            elif concl and concl != 'undetermined' and \
                    concl != recomputed.conclusion:
                out.append(Objection(
                    'structure', 'conclusion_inconsistent_with_bb',
                    f'结论 {concl!r} 与黑板重算的 '
                    f'{recomputed.conclusion!r} 不符'))
        except Exception as e:                       # noqa: BLE001
            out.append(Objection('structure', 'recompute_failed',
                                 f'无法重算合议：{type(e).__name__}: {e}'))

        # ⑤ 采纳的条目不能有占位证据
        for e in bb.entries():
            ev = [str(x).strip().lower() for x in (e.get('evidence') or [])]
            if ev and all(x in PLACEHOLDERS for x in ev):
                out.append(Objection('structure', 'placeholder_evidence',
                                     f'条目 {e["seq"]} 的证据全是占位符：'
                                     f'{e.get("evidence")}'))
        return out

    # ---------------- 语义层（LLM） ----------------
    def check_semantics(self, summary, bb) -> List[Objection]:
        if not self.available:
            return []
        try:
            return self._llm_check(summary, bb)
        except Exception:                            # noqa: BLE001
            return []

    def _llm_check(self, summary, bb) -> List[Objection]:
        import requests
        key = os.environ['LLM_API_KEY']
        sys_msg = (
            '你是诊断结论的审稿人。判断给定的合议结论是否**有证据支持**，'
            '以及是否忽略了黑板上不利于它的发现。\n'
            '只输出 JSON：{"objections":[{"code":"...","detail":"..."}]}\n'
            '若无问题，objections 为空数组。不要改变结论，只提出质疑。'
        )
        user = (f'合议结论：{summary.conclusion} ｜ '
                f'置信度 {summary.confidence:.2f} ｜ '
                f'一致度 {summary.agreement:.0%}\n'
                f'黑板全部条目：'
                f'{json.dumps(bb.entries(), ensure_ascii=False)[:4000]}')
        payload = {'model': self.model,
                   'messages': [{'role': 'system', 'content': sys_msg},
                                {'role': 'user', 'content': user}],
                   'temperature': 0.0, 'max_tokens': 500}
        r = requests.post(f'{self.base_url}/chat/completions',
                          headers={'Authorization': f'Bearer {key}',
                                   'Content-Type': 'application/json'},
                          json=payload, timeout=self.timeout)
        r.raise_for_status()
        txt = r.json()['choices'][0]['message'].get('content') or ''
        import re
        m = re.search(r'\{.*\}', txt, re.S)
        if not m:
            return []
        d = json.loads(m.group(0))
        rows = d.get('objections') or []
        if not isinstance(rows, list):
            return []
        out: List[Objection] = []
        for r_ in rows[:6]:
            code = str((r_ or {}).get('code') or 'semantic')[:48]
            det = str((r_ or {}).get('detail') or '')[:300]
            if det:
                out.append(Objection('semantics', code, det))
        return out

    # ---------------- 汇总 ----------------
    def critique(self, summary, bb) -> Critique:
        objs = self.check_structure(summary, bb)
        objs += self.check_semantics(summary, bb)
        src = 'llm' if self.available and any(
            o.level == 'semantics' for o in objs) else 'rule'
        return Critique(verdict=('challenge' if objs else 'pass'),
                        objections=objs,
                        conclusion=getattr(summary, 'conclusion', ''),
                        source=src)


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

    from blackboard import Blackboard
    from summary_agent import SummaryAgent, Summary

    ka = CriticAgent(use_llm=False)      # 自测只用结构层，保证可复现
    sa = SummaryAgent()

    # ① 正常结论：不质疑
    bb = Blackboard('S1')
    bb.post('D1_anomaly', 'verdict', '尖峰', evidence=('z=31',),
            confidence=0.8, quote='fault=spike')
    bb.post('D2_cross_target', 'verdict', '尖峰', evidence=('r=0.4',),
            confidence=0.7, quote='fault=spike')
    s = sa.consolidate(bb)
    c = ka.critique(s, bb)
    chk('正常结论不质疑', c.verdict == 'pass' and not c.objections)

    # ② 结论不在投票里 ⇒ 质疑
    bad = Summary('hallucinated', 0.9, 1.0, True, {'spike': 1.0})
    c2 = ka.critique(bad, bb)
    chk('凭空结论被质疑', c2.verdict == 'challenge')
    chk('质疑码正确',
        any(o.code == 'conclusion_not_in_votes' for o in c2.objections))

    # ③ 一致度与 consensus 不自洽 ⇒ 质疑
    over = Summary('spike', 0.9, 0.30, True, {'spike': 0.3})
    c3 = ka.critique(over, bb)
    chk('夸大一致被质疑',
        any(o.code == 'overclaimed_consensus' for o in c3.objections))

    # ④ 占位证据 ⇒ 质疑
    bb2 = Blackboard('S2')
    bb2.post('D1_anomaly', 'verdict', '尖峰', evidence=('', '—'),
             confidence=0.8, quote='fault=spike')
    s2 = sa.consolidate(bb2)
    c4 = ka.critique(s2, bb2)
    chk('占位证据被质疑',
        any(o.code == 'placeholder_evidence' for o in c4.objections))

    # ⑤ undetermined 带置信度 ⇒ 质疑
    und = Summary('undetermined', 0.5, 0.0, False, {})
    c5 = ka.critique(und, bb)
    chk('undetermined 带置信度被质疑',
        any(o.code == 'undetermined_has_confidence' for o in c5.objections))

    # ⑥ 全冲突但报一致 ⇒ 质疑
    bb3 = Blackboard('S3')
    for k in range(3):
        bb3.post(('D1_anomaly', 'D2_cross_target', 'D3_divergence')[k],
                 'hypothesis', f'类{k}', evidence=('x',), confidence=0.5,
                 quote=f'fault=cat{k}')
    s3 = sa.consolidate(bb3)
    fake = Summary('cat0', 0.9, 1.0, True, {'cat0': 1.0})
    c6 = ka.critique(fake, bb3)
    chk('伪造一致被质疑', c6.verdict == 'challenge')

    # ⑦ 批评不改结论
    chk('批评不改结论', c2.conclusion == 'hallucinated')
    chk('批评结果不含 decision', 'decision' not in c2.as_dict())

    # ⑧ 无 LLM 时语义层为空
    chk('无 LLM 无语义质疑', ka.check_semantics(s, bb) == [])

    print('=' * 74)
    print('critic_agent.py 自测')
    print('=' * 74)
    print(f'  通过 {ok} 项 ｜ 失败 {len(fail)}')
    for f in fail:
        print(f'    ❌ {f}')
    if not fail:
        print('  凭空结论/夸大一致/占位证据/undetermined 带置信度 全部可检出')
    return 0 if not fail else 1


if __name__ == '__main__':
    raise SystemExit(_self_test())
