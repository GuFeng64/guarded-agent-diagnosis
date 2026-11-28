# -*- coding: utf-8 -*-
"""diagnosis.py — 触发条件 + 三路诊断的编排骨架（第 1 步收尾）

## 依据
    AGENT_CHARTER.md 7.21：步骤 1「黑板 + 数据结构 + 触发条件」

## 两条互不依赖的能力
    ① `should_diagnose(...)` —— 触发条件（确定性，五条判据）
    ② `DiagnosisSession`     —— 把一个样品的三路诊断组织成一次会话，
                                每路独立写入黑板；任一路失败不影响其他两路

## 硬约束（验收 M2/M3）
    · 三路诊断**互不调用**：本模块只按顺序调用三个可调用对象，
      不提供任何"角色之间传消息"的接口
    · 诊断结果**不返回任何动作**：返回结构里没有 decision 字段，
      调用方无法据此改处置（M3 的结构性保证）

## 预算
    每路有独立超时；总轮数 ≤ 2；黑板条目上限由 Blackboard 控制
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from blackboard import Blackboard, BlackboardError

#: 单路诊断超时（秒）
ROLE_TIMEOUT = 30.0
#: 黑板条目上限
MAX_ENTRIES = 32


@dataclass
class Trigger:
    fired: bool
    reasons: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict:
        return {'fired': bool(self.fired), 'reasons': list(self.reasons)}


def should_diagnose(*, a1_reshoot: bool = False, ad_worst: Optional[str] = None,
                    closure_residual: Optional[float] = None,
                    closure_thr: float = 0.5,
                    sigma_rank_frac: Optional[float] = None,
                    sigma_top_frac: float = 0.10,
                    manual: bool = False) -> Trigger:
    """五条确定性触发判据。任一满足即触发诊断。

    a1_reshoot        : A1 判定需重拍
    ad_worst          : 适用域最严重项（'ok'/'suspect'/'extrapolation'/'impossible'）
    closure_residual  : 闭合残差绝对值（需与 closure_thr 同量纲）
    sigma_rank_frac   : 该样品 σ 在批内的相对秩（0=最不可疑，1=最可疑）
    manual            : 人工请求
    """
    r: List[str] = []
    if manual:
        r.append('manual')
    if a1_reshoot:
        r.append('a1_reshoot')
    if ad_worst in ('suspect', 'extrapolation', 'impossible'):
        r.append(f'ad_{ad_worst}')
    if (closure_residual is not None
            and abs(float(closure_residual)) > float(closure_thr)):
        r.append('closure')
    if (sigma_rank_frac is not None
            and float(sigma_rank_frac) >= 1.0 - float(sigma_top_frac)):
        r.append('high_sigma')
    return Trigger(fired=bool(r), reasons=r)


@dataclass
class DiagnosisResult:
    case_id: str
    trigger: Trigger
    ran: List[str] = field(default_factory=list)
    failed: List[str] = field(default_factory=list)
    digest: Dict = field(default_factory=dict)
    elapsed: float = 0.0

    def as_dict(self) -> Dict:
        return {'case_id': self.case_id,
                'trigger': self.trigger.as_dict(),
                'ran': list(self.ran), 'failed': list(self.failed),
                'digest': dict(self.digest),
                'elapsed': round(float(self.elapsed), 3)}

    # ⭐ 刻意不提供 decision 字段：诊断不参与动作选择（M3）


class DiagnosisSession:
    """一次诊断会话：组织三路诊断各自往黑板写发现。

    ## 用法
        sess = DiagnosisSession('S042', trigger)
        sess.run({'D1_anomaly': fn1, 'D2_cross_target': fn2,
                  'D3_divergence': fn3}, ctx=ctx)
        result = sess.finish()

    每个 `fn(bb, ctx)` 是一个可调用对象，负责往 `bb` 写它自己的发现。
    **它们之间没有任何通信通道**（只共享只追加的黑板）。
    """

    #: 允许参与的三路诊断角色
    ROLES = ('D1_anomaly', 'D2_cross_target', 'D3_divergence')

    def __init__(self, case_id: str, trigger: Trigger):
        self.bb = Blackboard(case_id, max_entries=MAX_ENTRIES)
        self.trigger = trigger
        self.case_id = str(case_id)
        self._ran: List[str] = []
        self._failed: List[str] = []
        self._t0 = time.perf_counter()

    def run(self, roles: Dict[str, Callable], ctx: Any = None) -> 'DiagnosisSession':
        """依次执行给定的角色（顺序不影响独立性）。单个失败被记录，不中断。"""
        for name, fn in roles.items():
            if name not in self.ROLES:
                self._failed.append(f'{name}: 非诊断角色')
                continue
            t0 = time.perf_counter()
            try:
                fn(self.bb, ctx)
                el = time.perf_counter() - t0
                if el > ROLE_TIMEOUT:
                    self._failed.append(f'{name}: 超时 {el:.1f}s')
                else:
                    self._ran.append(name)
            except BlackboardError as e:
                self._failed.append(f'{name}: 黑板错误 {e}')
            except Exception as e:                       # noqa: BLE001
                self._failed.append(f'{name}: {type(e).__name__}: {e}')
        return self

    def finish(self) -> DiagnosisResult:
        self.bb.close()                       # 汇总之后禁止再写
        return DiagnosisResult(
            case_id=self.case_id, trigger=self.trigger,
            ran=list(self._ran), failed=list(self._failed),
            digest=self.bb.digest(),
            elapsed=time.perf_counter() - self._t0)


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

    # ---------- 触发条件 ----------
    chk('无触发', not should_diagnose().fired)
    chk('A1 触发', should_diagnose(a1_reshoot=True).fired)
    chk('适用域触发', should_diagnose(ad_worst='extrapolation').fired)
    chk('适用域 ok 不触发', not should_diagnose(ad_worst='ok').fired)
    chk('闭合残差触发', should_diagnose(closure_residual=0.9,
                                       closure_thr=0.5).fired)
    chk('闭合残差未超不触发',
        not should_diagnose(closure_residual=0.3, closure_thr=0.5).fired)
    chk('σ 高位触发', should_diagnose(sigma_rank_frac=0.95).fired)
    chk('σ 低位不触发', not should_diagnose(sigma_rank_frac=0.5).fired)
    chk('人工触发', should_diagnose(manual=True).fired)
    t = should_diagnose(a1_reshoot=True, ad_worst='suspect',
                        closure_residual=1.0, manual=True)
    chk('多条件同时记录', len(t.reasons) == 4)

    # ---------- 三路并行写入 ----------
    trig = should_diagnose(a1_reshoot=True)

    def d1(bb, ctx):
        bb.post('D1_anomaly', 'hypothesis', '第 3 视图有基线漂移',
                evidence=('view=3',), confidence=0.7)

    def d2(bb, ctx):
        bb.post('D2_cross_target', 'hypothesis', 'Fat 与 TS 矛盾',
                target='Fat', confidence=0.6)

    def d3(bb, ctx):
        bb.post('D3_divergence', 'hypothesis', '视图 2 拖后腿',
                confidence=0.55)

    sess = DiagnosisSession('S042', trig)
    sess.run({'D1_anomaly': d1, 'D2_cross_target': d2,
              'D3_divergence': d3}, ctx={})
    res = sess.finish()
    chk('三路都执行', sorted(res.ran) == ['D1_anomaly', 'D2_cross_target',
                                          'D3_divergence'])
    chk('无失败', res.failed == [])
    chk('黑板 3 条', res.digest['n_entries'] == 3)
    chk('摘要三角色', len(res.digest['agents']) == 3)

    # M3：结果里没有 decision 字段
    chk('M3 结果不含 decision', 'decision' not in res.as_dict())
    chk('M3 摘要不含 decision', 'decision' not in res.digest)

    # 汇总后黑板已关闭
    chk('finish 后黑板关闭', sess.bb.closed)
    hit = False
    try:
        sess.bb.post('D1_anomaly', 'note', '再来一条')
    except BlackboardError:
        hit = True
    chk('M1 汇总后不可追加', hit)

    # ---------- 单路失败不中断 ----------
    def boom(bb, ctx):
        raise ValueError('故意失败')

    sess2 = DiagnosisSession('S043', trig)
    sess2.run({'D1_anomaly': boom, 'D2_cross_target': d2,
               'D3_divergence': d3}, ctx={})
    res2 = sess2.finish()
    chk('失败被记录', len(res2.failed) == 1 and 'D1_anomaly' in res2.failed[0])
    chk('其余两路仍完成', sorted(res2.ran) == ['D2_cross_target',
                                              'D3_divergence'])
    chk('失败时黑板仍有 2 条', res2.digest['n_entries'] == 2)

    # 非诊断角色被拒
    sess3 = DiagnosisSession('S044', trig)
    sess3.run({'S1_summary': d1}, ctx={})
    res3 = sess3.finish()
    chk('非诊断角色被拒', res3.ran == [] and len(res3.failed) == 1)

    # ---------- M2：三路互不调用（结构性）----------
    # 本模块不提供角色间通信接口；只按给定字典顺序调用
    chk('M2 无角色间通信接口',
        not hasattr(DiagnosisSession, 'send')
        and not hasattr(DiagnosisSession, 'relay'))

    # 调用顺序不影响黑板内容（只有 seq 顺序不同）
    sess4 = DiagnosisSession('S045', trig)
    sess4.run({'D3_divergence': d3, 'D1_anomaly': d1}, ctx={})
    r4 = sess4.finish()
    chk('调用顺序可变', r4.digest['n_entries'] == 2)

    print('=' * 72)
    print('diagnosis.py 自测')
    print('=' * 72)
    print(f'  通过 {ok} 项 ｜ 失败 {len(fail)}')
    for f in fail:
        print(f'    ❌ {f}')
    if not fail:
        print('  五条触发判据 ｜ 三路独立写入 ｜ 单路失败不中断 ｜ 结果不含动作')
    return 0 if not fail else 1


if __name__ == '__main__':
    raise SystemExit(_self_test())
