# -*- coding: utf-8 -*-
"""routing.py — 难度路由（确定性分档）

## 依据
    AGENT_CHARTER.md 第 7 章：缺口 G-C（全量调用 LLM 不划算）
    step527 实测：12 个样本中 LLM 只改变 1 个决策，真实损失改善 0.002，成本 18 次工具调用/样本

## 分档
    easy     ：规则直接决策，不调用 LLM
    standard ：单次提议 + 门控
    hard     ：提议 + 审议环 + 取证（含跨 Agent 复查）

## 判据（全部确定性，无 LLM 参与）
    ① threshold_crossing : 预测区间跨越任一分级阈值（判错档风险）
    ② high_sigma         : 该成分 σ 在批内高位（≥ 批内 80 分位）
    ③ degraded           : 批次存在分支缺失
    ④ high_regret        : 样本级期望损失在批内前 20%（预算竞争者）
    ⑤ out_of_domain      : 适用域判定为 suspect 及以上（可选，需传入适用域）

    ⚠️ 原计划的"区间宽度超过 1.5 倍保形半宽"不可用：
       区间是常数宽度（±q），该条件恒不成立，已替换为 ②。

## 分档规则
    命中 ③ 或 ⑤            ⇒ hard
    命中 ① 或 ④            ⇒ standard
    仅命中 ②               ⇒ standard
    全不命中               ⇒ easy
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

#: 分档名
TIERS = ('easy', 'standard', 'hard')

#: 批内分位阈值（默认值来自 step592 的扫描）
SIGMA_PCT = 80.0
REGRET_PCT = 80.0
#: 阈值邻近判据的边际系数：|ŷ − 阈值| < THR_MARGIN × q 视为"离阈值近"
#: ⚠️ 不用"区间跨阈值"（lo < thr ≤ hi）：常数宽度下该条件触发 78%，没有区分力
THR_MARGIN = 0.25


@dataclass
class RouteResult:
    tier: str                       # easy / standard / hard
    reasons: List[str] = field(default_factory=list)
    detail: Dict = field(default_factory=dict)

    def as_dict(self) -> Dict:
        return {'tier': self.tier, 'reasons': list(self.reasons)}


class Router:
    """难度路由：把样本分到三档。

    用法：
        r = Router(grade_thr=..., reportable=...)
        plan = r.route_batch(yhat, lo, hi, sigma, regret_score,
                             degraded=False, ad_worst=None)
        # plan['tiers'] 是长度 n 的列表
    """

    def __init__(self, grade_thr: Dict[str, Sequence[float]],
                 reportable: Sequence[str],
                 sigma_pct: float = SIGMA_PCT,
                 regret_pct: float = REGRET_PCT,
                 thr_margin: float = THR_MARGIN):
        self.grade_thr = dict(grade_thr or {})
        self.reportable = list(reportable)
        self.sigma_pct = float(sigma_pct)
        self.regret_pct = float(regret_pct)
        self.thr_margin = float(thr_margin)

    # ---------------- 单样本判据 ----------------
    def _crosses(self, t: str, yhat: float, q: float) -> bool:
        """预测值是否离该成分的某个分级阈值很近（|ŷ − 阈值| < margin × q）。

        ⚠️ 不用"区间跨阈值"：区间是常数宽度 ±q，而 q 相对阈值间距较大，
           该条件在 MEMS 上触发 78%，无法区分样本。
        """
        thr = self.grade_thr.get(t) or ()
        m = self.thr_margin * max(float(q), 1e-12)
        return any(abs(float(yhat) - float(x)) < m for x in thr)

    def route_one(self, target: str, yhat: float, q: float,
                  sigma_high: bool, regret_high: bool,
                  degraded: bool, ad_worst: Optional[str]) -> RouteResult:
        reasons = []
        if self._crosses(target, yhat, q):
            reasons.append('threshold_crossing')
        if sigma_high:
            reasons.append('high_sigma')
        if degraded:
            reasons.append('degraded')
        if regret_high:
            reasons.append('high_regret')
        if ad_worst in ('suspect', 'extrapolation', 'impossible'):
            reasons.append('out_of_domain')

        hard = ('degraded' in reasons) or ('out_of_domain' in reasons)
        std = ('threshold_crossing' in reasons) or ('high_regret' in reasons) \
            or ('high_sigma' in reasons)
        tier = 'hard' if hard else ('standard' if std else 'easy')
        return RouteResult(tier=tier, reasons=reasons)

    # ---------------- 批量 ----------------
    def route_batch(self, yhat: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                    sigma: np.ndarray, regret_score: Optional[np.ndarray] = None,
                    degraded: bool = False,
                    ad_worst: Optional[Sequence[str]] = None,
                    targets: Optional[Sequence[str]] = None) -> Dict:
        """返回逐样本分档与统计。

        yhat / lo / hi / sigma : (n, nt)
        regret_score           : (n,) 样本级期望损失；缺省时不计 ④
        ad_worst               : 长度 n 的适用域最严重项；缺省时不计 ⑤
        """
        targets = list(targets or self.targets)
        n, nt = yhat.shape
        # ② 的批内阈值：只对可报告成分算
        rep_idx = [targets.index(t) for t in self.reportable if t in targets]
        if rep_idx:
            sig_mean = sigma[:, rep_idx].mean(axis=1)
        else:
            sig_mean = sigma.mean(axis=1)
        sig_thr = float(np.percentile(sig_mean, self.sigma_pct))

        reg_thr = None
        if regret_score is not None:
            reg_thr = float(np.percentile(regret_score, self.regret_pct))

        tiers, det = [], []
        for i in range(n):
            # 样本级：取最严重的成分分档
            best = RouteResult(tier='easy')
            for t in self.reportable:
                if t not in targets:
                    continue
                ti = targets.index(t)
                qq = (float(hi[i, ti]) - float(lo[i, ti])) / 2.0
                r = self.route_one(
                    t, float(yhat[i, ti]), qq,
                    sigma_high=bool(sig_mean[i] >= sig_thr),
                    regret_high=(reg_thr is not None
                                 and float(regret_score[i]) >= reg_thr),
                    degraded=bool(degraded),
                    ad_worst=(ad_worst[i] if ad_worst is not None else None))
                if TIERS.index(r.tier) > TIERS.index(best.tier):
                    best = r
            tiers.append(best.tier)
            det.append(best.reasons)

        from collections import Counter
        cnt = Counter(tiers)
        return {
            'tiers': tiers,
            'reasons': det,
            'targets': targets,
            'counts': {k: int(cnt.get(k, 0)) for k in TIERS},
            'rate': {k: float(cnt.get(k, 0)) / n for k in TIERS},
            'n': n,
            'sigma_threshold': sig_thr,
            'regret_threshold': reg_thr,
            'degraded': bool(degraded),
        }

    #: 未传 targets 时的默认（与系统其它模块一致）
    targets: List[str] = ['Fat', 'Prot', 'Lact', 'TS', 'Urea']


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

    TGT = ['Fat', 'Prot', 'Lact', 'TS', 'Urea']
    REP = ['Fat', 'Prot', 'TS']
    THR = {'Fat': (4.0, 4.5, 5.0), 'Prot': (3.4, 3.7, 4.0),
           'TS': (13.5, 14.5, 15.5)}
    R = Router(THR, REP)

    # ① 不跨阈值、σ 低、无退化 ⇒ easy
    r = R.route_one('Fat', 4.2, 0.15, sigma_high=False, regret_high=False,
                    degraded=False, ad_worst=None)
    chk('全不命中 ⇒ easy', r.tier == 'easy' and r.reasons == [])

    # ② 跨阈值 ⇒ standard
    r = R.route_one('Fat', 3.98, 0.15, sigma_high=False, regret_high=False,
                    degraded=False, ad_worst=None)
    chk('跨阈值 ⇒ standard',
        r.tier == 'standard' and 'threshold_crossing' in r.reasons)

    # ③ 区间不跨阈值的边界
    r = R.route_one('Fat', 4.2, 0.15, sigma_high=False, regret_high=False,
                    degraded=False, ad_worst=None)
    chk('恰好不跨阈值 ⇒ easy', r.tier == 'easy')

    # ④ 退化 ⇒ hard
    r = R.route_one('Fat', 4.2, 0.15, sigma_high=False, regret_high=False,
                    degraded=True, ad_worst=None)
    chk('退化 ⇒ hard', r.tier == 'hard' and 'degraded' in r.reasons)

    # ⑤ 适用域越界 ⇒ hard
    for v in ('suspect', 'extrapolation', 'impossible'):
        r = R.route_one('Fat', 4.2, 0.15, sigma_high=False, regret_high=False,
                        degraded=False, ad_worst=v)
        chk(f'适用域 {v} ⇒ hard', r.tier == 'hard')
    r = R.route_one('Fat', 4.2, 0.15, sigma_high=False, regret_high=False,
                    degraded=False, ad_worst='ok')
    chk('适用域 ok ⇒ 不升档', r.tier == 'easy')

    # ⑥ σ 高 ⇒ standard
    r = R.route_one('Fat', 4.2, 0.15, sigma_high=True, regret_high=False,
                    degraded=False, ad_worst=None)
    chk('σ 高 ⇒ standard',
        r.tier == 'standard' and 'high_sigma' in r.reasons)

    # ⑦ 期望损失高 ⇒ standard
    r = R.route_one('Fat', 4.2, 0.15, sigma_high=False, regret_high=True,
                    degraded=False, ad_worst=None)
    chk('期望损失高 ⇒ standard',
        r.tier == 'standard' and 'high_regret' in r.reasons)

    # ⑧ 确定性：同输入必得同输出
    outs = set()
    for _ in range(50):
        o = R.route_one('Fat', 3.98, 0.15, True, True, False, 'suspect')
        outs.add((o.tier, tuple(o.reasons)))
    chk('确定性：50 次结果一致', len(outs) == 1)

    # ⑨ 批量：分档比例与三类都出现
    rng = np.random.default_rng(0)
    n = 200
    yhat = np.column_stack([rng.normal(4.2, 0.4, n),
                            rng.normal(3.5, 0.2, n),
                            rng.normal(4.7, 0.1, n),
                            rng.normal(14.0, 0.9, n),
                            rng.normal(20.0, 5.0, n)])
    q = np.array([0.15, 0.06, 0.08, 0.17, 4.0])
    lo = yhat - q
    hi = yhat + q
    sigma = np.abs(rng.normal(0.05, 0.02, (n, 5)))
    reg = np.abs(rng.normal(0.3, 0.2, n))
    plan = R.route_batch(yhat, lo, hi, sigma, regret_score=reg,
                         degraded=False, targets=TGT)
    chk('批量：返回 n 个分档', len(plan['tiers']) == n)
    chk('批量：三档之和等于 n', sum(plan['counts'].values()) == n)
    chk('批量：比例之和为 1',
        abs(sum(plan['rate'].values()) - 1.0) < 1e-9)
    chk('批量：σ 阈值是分位数', plan['sigma_threshold'] > 0)

    # ⑩ 退化 ⇒ 全批 hard
    plan2 = R.route_batch(yhat, lo, hi, sigma, regret_score=reg,
                          degraded=True, targets=TGT)
    chk('退化时全批 hard', plan2['counts']['hard'] == n)

    # ⑪ 确定性：两次调用完全一致
    plan3 = R.route_batch(yhat, lo, hi, sigma, regret_score=reg,
                          degraded=False, targets=TGT)
    chk('批量确定性', plan3['tiers'] == plan['tiers'])

    # ⑫ 适用域传入时生效
    adw = ['ok'] * n
    adw[0] = 'impossible'
    plan4 = R.route_batch(yhat, lo, hi, sigma, regret_score=reg,
                          ad_worst=adw, targets=TGT)
    chk('传入适用域 ⇒ 该样本升为 hard', plan4['tiers'][0] == 'hard')

    print('=' * 72)
    print('routing.py 自测')
    print('=' * 72)
    print(f'  通过 {ok} 项 ｜ 失败 {len(fail)}')
    for f in fail:
        print(f'    ❌ {f}')
    if not fail:
        print(f'  三档：{TIERS}')
    return 0 if not fail else 1


if __name__ == '__main__':
    raise SystemExit(_self_test())
