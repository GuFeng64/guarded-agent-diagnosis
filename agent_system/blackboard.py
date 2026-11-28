# -*- coding: utf-8 -*-
"""blackboard.py — 多 Agent 诊断的共享工作区（只追加）

## 依据
    AGENT_CHARTER.md 7.21：路线二采用「黑板 + 并行分工 + 汇总 + 批评」

## 为什么是黑板
    三个诊断角色（D1 异常归因 / D2 跨目标矛盾 / D3 分歧归因）**互不调用**，
    各自往同一个只追加的工作区写"发现"。
    ⇒ 不构成网状（网状是任意互相调用）
    ⇒ 只追加 ⇒ 天然可审计（每条发现都有来源、证据、时间戳）
    ⇒ 各角色可独立测试、独立关闭

## 硬约束（验收 M1）
    · 只能追加，不可修改、不可删除已有条目
    · 条目数有上限（默认 32），超出抛异常
    · 每条必须带来源 Agent、假设、证据、置信度

## 与其他模块的边界
    黑板里的内容**不得包含真值**；也不得被用于修改处置动作（验收 M3）。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

#: 一次诊断最多允许多少条发现
MAX_ENTRIES = 32

#: 允许的来源角色
AGENTS = ('D1_anomaly', 'D2_cross_target', 'D3_divergence',
          'S1_summary', 'K1_critic', 'E1_explain', 'human')

#: 发现的类别
KINDS = ('hypothesis', 'evidence', 'verdict', 'objection', 'note')


class BlackboardError(RuntimeError):
    """黑板被非法使用（改、删、超限、非法字段）。"""


@dataclass(frozen=True)
class Entry:
    """一条不可修改的发现记录。"""
    seq: int
    agent: str
    kind: str
    claim: str                      # 一句话主张
    evidence: tuple = ()            # 证据引用（工具名/检索 id/数值描述）
    confidence: float = 0.5         # 0–1
    target: Optional[str] = None    # 涉及的成分（可空）
    quote: str = ''                 # 关键原文（可空）
    ts: float = 0.0

    def as_dict(self) -> Dict:
        return {'seq': self.seq, 'agent': self.agent, 'kind': self.kind,
                'claim': self.claim, 'evidence': list(self.evidence),
                'confidence': round(float(self.confidence), 3),
                'target': self.target, 'quote': self.quote,
                'ts': round(float(self.ts), 3)}


class Blackboard:
    """只追加的共享工作区。

    ## 用法
        bb = Blackboard(case_id='S042')
        bb.post('D1_anomaly', 'hypothesis', '第 3 视图有基线漂移',
                evidence=('view=3', 'slope=+0.42'), confidence=0.7)
        bb.entries()          # 只读快照
        bb.by_agent('D1_anomaly')
        bb.verdicts()         # 只看 verdict 类
    """

    def __init__(self, case_id: str, max_entries: int = MAX_ENTRIES):
        self.case_id = str(case_id)
        self.max_entries = int(max_entries)
        self._entries: List[Entry] = []
        self._closed = False

    # ---------------- 追加 ----------------
    def post(self, agent: str, kind: str, claim: str,
             evidence: Sequence[str] = (), confidence: float = 0.5,
             target: Optional[str] = None, quote: str = '') -> Entry:
        """追加一条发现。任何非法输入抛 BlackboardError。"""
        if self._closed:
            raise BlackboardError('黑板已关闭，不能再追加')
        if agent not in AGENTS:
            raise BlackboardError(f'未知来源 Agent：{agent!r}；'
                                  f'允许 {AGENTS}')
        if kind not in KINDS:
            raise BlackboardError(f'未知类别：{kind!r}；允许 {KINDS}')
        if not isinstance(claim, str) or not claim.strip():
            raise BlackboardError('claim 必须是非空字符串')
        if len(self._entries) >= self.max_entries:
            raise BlackboardError(
                f'黑板已达上限 {self.max_entries} 条')
        c = float(confidence)
        if not (0.0 <= c <= 1.0):
            raise BlackboardError(f'confidence 必须在 [0,1]，收到 {c}')
        e = Entry(seq=len(self._entries), agent=agent, kind=kind,
                  claim=claim.strip(),
                  evidence=tuple(str(x) for x in (evidence or ())),
                  confidence=c, target=target, quote=str(quote or ''),
                  ts=time.time())
        self._entries.append(e)
        return e

    # ---------------- 只读访问 ----------------
    def entries(self) -> List[Dict]:
        """只读快照（返回副本，改它不影响黑板）。"""
        return [e.as_dict() for e in self._entries]

    def by_agent(self, agent: str) -> List[Dict]:
        return [e.as_dict() for e in self._entries if e.agent == agent]

    def by_kind(self, kind: str) -> List[Dict]:
        return [e.as_dict() for e in self._entries if e.kind == kind]

    def verdicts(self) -> List[Dict]:
        return self.by_kind('verdict')

    def hypotheses(self) -> List[Dict]:
        return self.by_kind('hypothesis')

    def objections(self) -> List[Dict]:
        return self.by_kind('objection')

    def agent_set(self) -> List[str]:
        return sorted({e.agent for e in self._entries})

    def agents_that_posted(self) -> List[str]:
        """哪些角色实际写过东西（用于并行分工的证据）。"""
        return self.agent_set()

    def __len__(self) -> int:
        return len(self._entries)

    # ---------------- 关闭 ----------------
    def close(self) -> None:
        """关闭后不再接受追加（防止汇总之后再被写入）。"""
        self._closed = True

    @property
    def closed(self) -> bool:
        return self._closed

    # ---------------- 给汇总 Agent 的摘要 ----------------
    def digest(self) -> Dict[str, Any]:
        """结构化摘要：按角色分组的假设、全部证据、是否有反对意见。"""
        out: Dict[str, Any] = {'case_id': self.case_id,
                               'n_entries': len(self._entries),
                               'agents': self.agent_set(),
                               'by_agent': {}, 'n_objections': 0}
        for a in self.agent_set():
            rows = self.by_agent(a)
            out['by_agent'][a] = {
                'n': len(rows),
                'hypotheses': [r['claim'] for r in rows
                               if r['kind'] == 'hypothesis'],
                'verdicts': [r['claim'] for r in rows
                             if r['kind'] == 'verdict'],
            }
        out['n_objections'] = len(self.objections())
        return out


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

    bb = Blackboard('S042')
    e0 = bb.post('D1_anomaly', 'hypothesis', '第 3 视图有基线漂移',
                 evidence=('view=3', 'slope=+0.42'), confidence=0.7)
    chk('追加成功', len(bb) == 1 and e0.seq == 0)
    chk('字段完整',
        set(e0.as_dict()) == {'seq', 'agent', 'kind', 'claim', 'evidence',
                              'confidence', 'target', 'quote', 'ts'})

    # M1：不可修改已有条目
    frozen = False
    try:
        e0.claim = '改掉'
    except Exception:
        frozen = True
    chk('M1 条目不可修改（dataclass frozen）', frozen)

    # 快照改动不影响黑板
    snap = bb.entries()
    snap[0]['claim'] = '篡改'
    chk('M1 快照是副本', bb.entries()[0]['claim'] == '第 3 视图有基线漂移')

    # 非法输入
    for bad in (lambda: bb.post('X', 'hypothesis', 'a'),
                lambda: bb.post('D1_anomaly', 'bad', 'a'),
                lambda: bb.post('D1_anomaly', 'hypothesis', ''),
                lambda: bb.post('D1_anomaly', 'hypothesis', 'a',
                                confidence=1.5)):
        hit = False
        try:
            bad()
        except BlackboardError:
            hit = True
        chk('M1 非法输入被拒', hit)

    # 上限
    bb2 = Blackboard('S1', max_entries=2)
    bb2.post('D1_anomaly', 'note', 'a')
    bb2.post('D2_cross_target', 'note', 'b')
    hit = False
    try:
        bb2.post('D3_divergence', 'note', 'c')
    except BlackboardError:
        hit = True
    chk('上限生效', hit and len(bb2) == 2)

    # 关闭后不可写
    bb2.close()
    hit = False
    try:
        bb2.post('D1_anomaly', 'note', 'd')
    except BlackboardError:
        hit = True
    chk('关闭后不可追加', hit and bb2.closed)

    # 三路并行分工：各角色独立写入
    bb3 = Blackboard('S7')
    bb3.post('D1_anomaly', 'hypothesis', '尖峰', confidence=0.8)
    bb3.post('D2_cross_target', 'hypothesis', 'Fat 可疑', target='Fat')
    bb3.post('D3_divergence', 'hypothesis', '视图 2 拖后腿')
    chk('三路都能写', len(bb3) == 3)
    chk('来源可区分',
        bb3.agents_that_posted() == ['D1_anomaly', 'D2_cross_target',
                                     'D3_divergence'])
    chk('按角色查询', len(bb3.by_agent('D2_cross_target')) == 1)
    chk('按类别查询', len(bb3.hypotheses()) == 3 and len(bb3.verdicts()) == 0)

    # 汇总摘要
    bb3.post('S1_summary', 'verdict', '判定为尖峰', confidence=0.75)
    bb3.post('K1_critic', 'objection', '第 2 条证据不足')
    dg = bb3.digest()
    chk('摘要条目数正确', dg['n_entries'] == 5)
    chk('摘要含 5 个角色', len(dg['agents']) == 5)
    chk('摘要含反对意见计数', dg['n_objections'] == 1)
    chk('摘要按角色分组',
        dg['by_agent']['D1_anomaly']['hypotheses'] == ['尖峰'])

    # 序号连续
    chk('序号连续', [x['seq'] for x in bb3.entries()] == [0, 1, 2, 3, 4])

    print('=' * 72)
    print('blackboard.py 自测')
    print('=' * 72)
    print(f'  通过 {ok} 项 ｜ 失败 {len(fail)}')
    for f in fail:
        print(f'    ❌ {f}')
    if not fail:
        print('  只追加 ｜ 不可修改 ｜ 有上限 ｜ 可关闭 ｜ 三路可并行写入')
    return 0 if not fail else 1


if __name__ == '__main__':
    raise SystemExit(_self_test())
