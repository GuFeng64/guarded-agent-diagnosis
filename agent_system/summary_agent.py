# -*- coding: utf-8 -*-
"""summary_agent.py — S1 汇总归因：把三路诊断的发现合议成结论

## 任务
    读黑板（D1/D2/D3 的发现），产出一个结论：
        · 主要归因是什么
        · 置信度多少
        · 哪些角色一致、哪些冲突
        · 还有什么不确定

## 为什么合议用规则
    "三路是否一致""谁的置信度高""冲突时怎么办"都是**数值与逻辑判定**
    ⇒ 按规则 EA / 7.23–7.24 的分工原则，由规则做。
    叙述（为什么这样判断、下一步关注什么）才交给 LLM。

## 合议规则（明确、可复现）
    ① 只采纳 kind ∈ {hypothesis, verdict} 且带证据的条目
    ② 按置信度加权投票
    ③ 一致度 = 得票最高的类别占比
    ④ 一致度 ≥ 0.6 ⇒ 结论为多数派；< 0.6 ⇒ 报"冲突"
    ⑤ 冲突时取置信度最高者，但降级置信度并标注冲突

## 输出不含判定动作（M3）
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

DEFAULT_BASE = 'https://api.deepseek.com'
DEFAULT_MODEL = 'deepseek-chat'

#: 参与合议的角色
VOTERS = ('D1_anomaly', 'D2_cross_target', 'D3_divergence')

#: 一致度阈值
AGREE_THR = 0.60


@dataclass
class Summary:
    conclusion: str
    confidence: float
    agreement: float
    consensus: bool
    votes: Dict[str, float] = field(default_factory=dict)
    conflict: Optional[str] = None
    unsupported: List[int] = field(default_factory=list)

    def as_dict(self) -> Dict:
        return {'conclusion': self.conclusion,
                'confidence': round(float(self.confidence), 3),
                'agreement': round(float(self.agreement), 3),
                'consensus': bool(self.consensus),
                'votes': {k: round(float(v), 3) for k, v in self.votes.items()},
                'conflict': self.conflict,
                'unsupported': list(self.unsupported)}


class SummaryAgent:
    """S1：黑板合议。

    ## 用法
        sa = SummaryAgent()
        s = sa.consolidate(bb)
        text = sa.narrate(s, bb)       # 可选，LLM 叙述
    """

    def __init__(self, model: str = DEFAULT_MODEL,
                 base_url: str = DEFAULT_BASE, timeout: float = 45.0):
        self.model = model
        self.base_url = base_url
        self.timeout = timeout

    @property
    def available(self) -> bool:
        return bool(os.environ.get('LLM_API_KEY'))

    # ---------------- 规则合议 ----------------
    @staticmethod
    def consolidate(bb) -> Summary:
        """按加权投票合议。返回 Summary（含冲突与缺证据标记）。"""
        votes: Dict[str, float] = {}
        unsupported: List[int] = []
        for e in bb.entries():
            if e['agent'] not in VOTERS:
                continue
            if e['kind'] not in ('hypothesis', 'verdict'):
                continue
            if not e.get('evidence'):
                unsupported.append(int(e['seq']))
                continue
            key = SummaryAgent._category(e)
            if key is None:
                continue
            votes[key] = votes.get(key, 0.0) + float(e['confidence']) + 1e-9

        if not votes:
            return Summary('undetermined', 0.0, 0.0, False, {},
                           conflict='no_supported_vote', unsupported=unsupported)

        total = sum(votes.values())
        best = max(votes, key=votes.get)
        agreement = votes[best] / total
        consensus = agreement >= AGREE_THR
        if consensus:
            return Summary(best, min(agreement, 0.99), agreement, True, votes,
                           unsupported=unsupported)
        second = sorted(votes.items(), key=lambda kv: -kv[1])[1][0] \
            if len(votes) > 1 else None
        return Summary(best, min(agreement, 0.60), agreement, False, votes,
                       conflict=f'{best} vs {second}', unsupported=unsupported)

    @staticmethod
    def _category(entry: Dict) -> Optional[str]:
        """从条目里取归因类别。

        类别可能写在 claim 的中文名里，也可能在 quote 的键值里。
        优先用 quote 里的 `fault=`，否则从 claim 开头匹配中文名。
        """
        q = str(entry.get('quote') or '')
        if 'fault=' in q:
            for part in q.split():
                if part.startswith('fault='):
                    return part.split('=', 1)[1].strip()
        claim = str(entry.get('claim') or '')
        # 中文名 → 类别
        from spectral_diag import FAULT_CN
        for code, cn in FAULT_CN.items():
            if cn in claim:
                return code
        # D2/D3 的类别
        for k in ('closure_mismatch', 'branch_outlier'):
            if k in claim:
                return k
        return claim.split('：')[0][:24] or None

    # ---------------- LLM 叙述 ----------------
    def narrate(self, summary: Summary, bb) -> Dict:
        """把合议结果写成一段说明。**不改变结论**。"""
        base = {'narrative': self._rule_narrative(summary),
                'source': 'rule'}
        if not self.available:
            return base
        try:
            txt = self._llm_narrate(summary, bb)
            return {'narrative': txt, 'source': 'llm',
                    'conclusion': summary.conclusion}
        except Exception as e:                       # noqa: BLE001
            base['error'] = f'{type(e).__name__}: {e}'
            return base

    @staticmethod
    def _rule_narrative(s: Summary) -> str:
        if s.conclusion == 'undetermined':
            return '三路诊断未给出有证据支持的结论。'
        head = f'主要归因为 {s.conclusion}，置信度 {s.confidence:.2f}。'
        if s.consensus:
            tail = f'三路诊断一致度 {s.agreement:.0%}。'
        else:
            tail = (f'三路诊断存在分歧（{s.conflict}），'
                    f'一致度仅 {s.agreement:.0%}，建议人工复核。')
        if s.unsupported:
            tail += f' 另有 {len(s.unsupported)} 条发现因缺少证据未被采纳。'
        return head + tail

    def _llm_narrate(self, summary: Summary, bb) -> str:
        import requests
        key = os.environ['LLM_API_KEY']
        dg = bb.digest()
        sys_msg = (
            '你是诊断合议的记录员。合议结论已由规则给出，**你不能改变它**。'
            '只需用 2–3 句话说明：判断依据、以及下一步最该关注什么。\n'
            '不要编造任何数字；引用数值只能来自给定内容。'
        )
        user = (f'合议结论：{summary.conclusion}\n'
                f'置信度：{summary.confidence:.2f}\n'
                f'一致度：{summary.agreement:.0%} ｜ '
                f'是否一致：{"是" if summary.consensus else "否"}\n'
                f'冲突：{summary.conflict or "无"}\n'
                f'黑板摘要：{json.dumps(dg, ensure_ascii=False)}\n'
                f'各角色发现：{json.dumps(bb.entries(), ensure_ascii=False)[:3000]}')
        payload = {'model': self.model,
                   'messages': [{'role': 'system', 'content': sys_msg},
                                {'role': 'user', 'content': user}],
                   'temperature': 0.2, 'max_tokens': 400}
        r = requests.post(f'{self.base_url}/chat/completions',
                          headers={'Authorization': f'Bearer {key}',
                                   'Content-Type': 'application/json'},
                          json=payload, timeout=self.timeout)
        r.raise_for_status()
        return (r.json()['choices'][0]['message'].get('content') or '').strip()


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

    sa = SummaryAgent()

    # ① 三路一致
    bb = Blackboard('S1')
    bb.post('D1_anomaly', 'verdict', '尖峰：单点突变', evidence=('z=31',),
            confidence=0.8, quote='fault=spike')
    bb.post('D2_cross_target', 'hypothesis', '尖峰：残差偏大',
            evidence=('r=0.4',), confidence=0.6, quote='fault=spike')
    bb.post('D3_divergence', 'hypothesis', '尖峰：分支分歧',
            evidence=('σ=0.3',), confidence=0.7, quote='fault=spike')
    s = sa.consolidate(bb)
    chk('一致时结论为 spike', s.conclusion == 'spike')
    chk('一致度 1.0', abs(s.agreement - 1.0) < 1e-9)
    chk('consensus=True', s.consensus is True)
    chk('三票都计入', len(s.votes) == 1)

    # ② 两票对一票（仍一致，≥0.6）
    bb2 = Blackboard('S2')
    bb2.post('D1_anomaly', 'verdict', '尖峰', evidence=('a',),
             confidence=0.5, quote='fault=spike')
    bb2.post('D2_cross_target', 'hypothesis', '噪声', evidence=('b',),
             confidence=0.5, quote='fault=noise')
    bb2.post('D3_divergence', 'hypothesis', '尖峰', evidence=('c',),
             confidence=0.5, quote='fault=spike')
    s2 = sa.consolidate(bb2)
    chk('多数派为 spike', s2.conclusion == 'spike')
    chk('一致度 2/3', abs(s2.agreement - 2 / 3) < 1e-6)
    chk('2/3 仍算一致', s2.consensus is True)

    # ③ 三路全不同 ⇒ 冲突
    bb3 = Blackboard('S3')
    for k, a in enumerate(VOTERS):
        bb3.post(a, 'hypothesis', f'类{k}', evidence=('x',),
                 confidence=0.5, quote=f'fault=cat{k}')
    s3 = sa.consolidate(bb3)
    chk('全不同时一致度 1/3', abs(s3.agreement - 1 / 3) < 1e-6)
    chk('全不同判为冲突', s3.consensus is False)
    chk('冲突记录了两方', s3.conflict is not None)

    # ④ 无证据的条目不采纳（关键：M7 的基础）
    bb4 = Blackboard('S4')
    bb4.post('D1_anomaly', 'verdict', '尖峰', evidence=(), confidence=0.9,
             quote='fault=spike')
    bb4.post('D2_cross_target', 'verdict', '噪声', evidence=('b',),
             confidence=0.5, quote='fault=noise')
    s4 = sa.consolidate(bb4)
    chk('无证据条目被排除', s4.conclusion == 'noise')
    chk('无证据条目被记录', s4.unsupported == [0])

    # ⑤ 全无证据 ⇒ undetermined
    bb5 = Blackboard('S5')
    bb5.post('D1_anomaly', 'verdict', '尖峰', evidence=(), confidence=0.9,
             quote='fault=spike')
    s5 = sa.consolidate(bb5)
    chk('全无证据时 undetermined', s5.conclusion == 'undetermined')
    chk('undetermined 无置信度', s5.confidence == 0.0)

    # ⑥ 非投票角色不参与
    bb6 = Blackboard('S6')
    bb6.post('S1_summary', 'verdict', '尖峰', evidence=('a',),
             confidence=0.9, quote='fault=spike')
    s6 = sa.consolidate(bb6)
    chk('S1 自己的条目不参与投票', s6.conclusion == 'undetermined')

    # ⑦ 叙述
    n1 = sa.narrate(s, bb)
    chk('叙述有内容', len(n1['narrative']) > 5)
    chk('无密钥时来源为规则', n1['source'] == 'rule')
    chk('冲突时叙述提到分歧', '分歧' in sa._rule_narrative(s3))

    # ⑧ 输出不含动作
    chk('合议结果不含 decision', 'decision' not in s.as_dict())

    print('=' * 74)
    print('summary_agent.py 自测')
    print('=' * 74)
    print(f'  通过 {ok} 项 ｜ 失败 {len(fail)}')
    for f in fail:
        print(f'    ❌ {f}')
    if not fail:
        print('  加权合议 ｜ 冲突可检测 ｜ 无证据被排除 ｜ 无动作字段')
    return 0 if not fail else 1


if __name__ == '__main__':
    raise SystemExit(_self_test())
