# -*- coding: utf-8 -*-
"""branch_consistency.py — D2 分支一致性检验（真正的 D2）

## 为什么是"分支一致性"而不是"成分一致性"
    本系统一个光谱预测所有成分，成分误差相关、总固形物由结构性闭合产生
    ⇒ 成分之间的守恒关系在预测值上自动成立，拿它做检验必然退化。

    但**五个分支是同一张光谱的五种独立读法**：
        b1 / CNN / soft15 / soft40 / group
    它们用的是不同架构、不同容量的模型。它们一致，说明这份测量稳定；
    它们吵起来，说明这份测量本身有问题。这才是本系统里真实存在的一致性。

## 两个角色分工
    D2 分支一致性检验：**严重度**，各分支是否一致，一致到什么程度
    D3 分歧归因：      **归因**，若不一致，哪个分支离群

## 核心改进（step636/637 实测）
    原先的风险估计用常数宽度：w = q，**完全不用 σ**
    ⇒ 五分支吵翻天的样品与完全一致的样品，只要 ŷ 相同，风险相同

    改成 σ 感知：w = q · (σ/σ_typical)^γ，γ = 0.5

    实测（297 样品）：
        基线  AUC 0.7377  决策损失 49.00
        γ=0.5 AUC 0.7502  决策损失 47.80  （Δ −1.20）
    叠加 σ 离散度的学习版：损失 46.20（Δ −2.80）

## 与报告区间的关系（必须分开）
    报告给用户的区间仍用**常数 q**：需要边际覆盖保证。
    σ 感知宽度只用于**风险估计与排序**：需要样本级区分度。
    实测 σ 缩放会把覆盖从 90.9% 拉到 89.6%，所以两者不能混用。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

#: 默认缩放指数（step636 实测最优：AUC 最高、损失下降）
GAMMA = 0.5


@dataclass
class BranchConsistency:
    """一次分支一致性检验的结果。"""
    sigma_ratio: List[float]      # 各成分 σ / 典型 σ
    sigma_sum: float              # 归一化 σ 之和
    sigma_dispersion: float       # σ 的相对离散度
    consistent: bool              # 是否在常见范围内
    severity: float               # 0 起，越大越不一致
    evidence: List[str]

    def as_dict(self) -> Dict:
        return {'sigma_ratio': [round(float(x), 4)
                                for x in self.sigma_ratio],
                'sigma_sum': round(float(self.sigma_sum), 4),
                'sigma_dispersion': round(float(self.sigma_dispersion), 4),
                'consistent': bool(self.consistent),
                'severity': round(float(self.severity), 4),
                'evidence': list(self.evidence)}


class BranchConsistencyChecker:
    """D2：分支一致性检验。

    ## 用法
        ck = BranchConsistencyChecker(sigma_typical=[0.31, 0.11, 0.35])
        out = ck.check(sigma_row=[0.18, 0.06, 0.21])
        # out.severity 越大表示五分支越不一致
    """

    def __init__(self, sigma_typical: Sequence[float],
                 consistent_thr: float = 1.5):
        self.typ = np.asarray(sigma_typical, dtype=float)
        if np.any(self.typ <= 0):
            raise ValueError('sigma_typical 必须全为正')
        #: severity 超过该值判为"不一致"
        self.thr = float(consistent_thr)

    @classmethod
    def fit(cls, sigma_train: np.ndarray,
            consistent_thr: float = 1.5) -> 'BranchConsistencyChecker':
        """从训练集 σ 的中位数估计典型尺度。"""
        a = np.asarray(sigma_train, dtype=float)
        typ = np.median(a, axis=0)
        typ = np.where(typ <= 0, np.maximum(np.abs(a).mean(axis=0), 1e-9),
                       typ)
        return cls(typ, consistent_thr=consistent_thr)

    def check(self, sigma_row: Sequence[float]) -> BranchConsistency:
        s = np.asarray(sigma_row, dtype=float)
        ratio = s / self.typ
        total = float(ratio.sum())
        disp = float(ratio.std() / (ratio.mean() + 1e-12))
        sev = total / len(ratio)
        ev = [f'{k}: σ/典型 = {r:.2f}' for k, r in enumerate(ratio)]
        ev.append(f'归一化 σ 之和 = {total:.2f}')
        ev.append(f'σ 相对离散度 = {disp:.3f}')
        return BranchConsistency(
            sigma_ratio=[float(x) for x in ratio],
            sigma_sum=total, sigma_dispersion=disp,
            consistent=bool(sev <= self.thr),
            severity=sev, evidence=ev)


def sigma_aware_width(q: Sequence[float], sigma_row: Sequence[float],
                      sigma_typical: Sequence[float],
                      gamma: float = GAMMA) -> np.ndarray:
    """σ 感知的积分宽度：w = q · (σ/σ_typical)^γ。

    ⚠️ 只用于**风险估计**，不要用于报告区间（会破坏覆盖保证）。
    """
    qa = np.asarray(q, dtype=float)
    s = np.asarray(sigma_row, dtype=float)
    t = np.asarray(sigma_typical, dtype=float)
    g = max(0.0, min(float(gamma), 2.0))
    return qa * np.power(np.maximum(s, 1e-12) / np.maximum(t, 1e-12), g)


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

    ck = BranchConsistencyChecker([0.31, 0.11, 0.35], consistent_thr=1.5)

    # ① 典型尺度
    o1 = ck.check([0.31, 0.11, 0.35])
    chk('典型样本 severity = 1.0', abs(o1.severity - 1.0) < 1e-9)
    chk('典型样本判为一致', o1.consistent is True)
    chk('三个比值为 1', all(abs(r - 1.0) < 1e-9 for r in o1.sigma_ratio))

    # ② 一致但不典型（整体偏大）
    o2 = ck.check([0.62, 0.22, 0.70])
    chk('整体翻倍 severity = 2.0', abs(o2.severity - 2.0) < 1e-9)
    chk('整体翻倍判为不一致', o2.consistent is False)

    # ③ 只有一个成分异常 ⇒ 离散度大
    o3 = ck.check([0.31, 0.11, 1.40])
    chk('单成分异常时离散度 > 0.3', o3.sigma_dispersion > 0.3)
    # ⭐ 关键：整体翻倍与单点爆掉的 severity 相同（都是 2.0），
    #    只有离散度能把两者分开 ⇒ 这就是为什么要两个特征
    chk('单成分异常时 severity 也是 2.0',
        abs(o3.severity - 2.0) < 1e-9)
    chk('两者 severity 相同',
        abs(o2.severity - o3.severity) < 1e-9)
    chk('离散度能把两者分开',
        abs(o2.sigma_dispersion) < 1e-9
        and o3.sigma_dispersion > 0.3)

    # ④ 全零不崩
    o4 = ck.check([0.0, 0.0, 0.0])
    chk('全零落在一致区间', o4.consistent is True)
    chk('全零 severity = 0', abs(o4.severity) < 1e-9)

    # ⑤ fit 从训练集中位数估计
    rng = np.random.default_rng(0)
    sig_tr = np.abs(rng.normal(0.3, 0.05, size=(200, 3)))
    ck2 = BranchConsistencyChecker.fit(sig_tr)
    chk('fit 得到三个典型尺度', len(ck2.typ) == 3)
    chk('fit 结果接近中位数',
        abs(float(ck2.typ[0]) - float(np.median(sig_tr[:, 0]))) < 1e-9)

    # ⑥ σ 感知宽度
    w0 = sigma_aware_width([0.31, 0.11, 0.35], [0.31, 0.11, 0.35],
                           [0.31, 0.11, 0.35], gamma=0.5)
    chk('典型样本宽度等于 q',
        np.allclose(w0, [0.31, 0.11, 0.35]))
    w2 = sigma_aware_width([0.31, 0.11, 0.35], [1.24, 0.44, 1.40],
                           [0.31, 0.11, 0.35], gamma=0.5)
    chk('σ 翻四倍时宽度翻倍', np.allclose(w2, [0.62, 0.22, 0.70]))
    wg0 = sigma_aware_width([0.31, 0.11, 0.35], [1.24, 0.44, 1.40],
                            [0.31, 0.11, 0.35], gamma=0.0)
    chk('gamma=0 退化为常数 q', np.allclose(wg0, [0.31, 0.11, 0.35]))

    # ⑦ 输出字段
    chk('输出含全部字段',
        set(c2 := o1.as_dict()) == {'sigma_ratio', 'sigma_sum',
                                    'sigma_dispersion', 'consistent',
                                    'severity', 'evidence'})
    chk('证据非空', len(o1.evidence) >= 4)

    # ⑧ 非法输入
    hit = False
    try:
        BranchConsistencyChecker([0.0, 0.1, 0.2])
    except ValueError:
        hit = True
    chk('典型尺度含零时抛错', hit)

    print('=' * 74)
    print('branch_consistency.py 自测')
    print('=' * 74)
    print(f'  通过 {ok} 项 ｜ 失败 {len(fail)}')
    for f in fail:
        print(f'    ❌ {f}')
    if not fail:
        print('  σ 感知宽度 ｜ 严重度与离散度可分 ｜ 全零不崩 ｜ 字段完整')
    return 0 if not fail else 1


if __name__ == '__main__':
    raise SystemExit(_self_test())
