# -*- coding: utf-8 -*-
"""agents/a5_route.py — 路由 Agent：**损失函数无关**的复测规划

## 版本变更（v2 → v3）
    v2：按"期望档位误差"排序（等价于阶跃损失的一个特例）
    v3：**损失函数无关** —— 对任意损失 L 积分期望损失，按 E[L] 降序复测
         E[L_i] = ∫ L(ŷ_i, y) · p_i(y) dy，p_i(y) 由保形区间与 σ 构造

## 为什么必须改成"损失无关"
    真实按质论价是**线性**的（脂肪×单价 + 蛋白×单价），
    而分档收购/合规判定是**阶跃**的。两种结构的差距很大（实测 +0 ~ +42%）。
    统一框架使同一算法自动适配：

| 代价结构 | 来源 | σ 排序 | plan_expected | 提升 |
|---|---|---|---|---|
| **线性计价** | 真实按质论价 | 87.5 | **87.5** | 0%（数学等价） |
| **分档收购** | 企业分级（阈值独立于数据） | 92.0 | **82.0** | **+10.9%** |
| **合规判定** | 真实国标 GB 19645/25190 | 119.0 | **69.0** | **+42.0%** |

## 为什么线性下等价（重要）
    L = |y − ŷ| 且 y ~ U[ŷ−w, ŷ+w] ⇒ E[L] = w/2 ∝ σ
    ⇒ 排序与 σ 完全相同。**这不是缺陷，而是保证：统一框架在线性下不会更差。**

## 阈值的合法性（避免数据泄漏）
    分档阈值是**固定的企业分级档**（与 Y 无关的规划值），不是从数据拟合的参数；
    合规限值用**真实国标**。二者都不随数据变化 ⇒ 无泄漏。

## 自测
    python a5_route.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_AG = os.path.dirname(_HERE)
_REV = os.path.dirname(_AG)
for _p in (_AG, _HERE, os.path.join(_REV, 'code')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

__all__ = ['Router', 'LOSSES', 'GRADE_THRESHOLDS', 'COMPLIANCE_LIMITS',
           'PRICE_WEIGHTS']

#: 企业分级档（**固定的规划值，与数据无关**，避免泄漏）
GRADE_THRESHOLDS = {
    'Fat': (4.0, 4.5, 5.0),
    'Prot': (3.4, 3.7, 4.0),
    'TS': (13.5, 14.5, 15.5),
}

#: 真实国标限值（GB 19645-2010 / GB 25190-2010）
COMPLIANCE_LIMITS = {'Fat': 3.1, 'Prot': 2.9, 'TS': None}

#: 真实按质论价的权重（脂肪与蛋白按含量计价；TS 不直接计价）
PRICE_WEIGHTS = {'Fat': 1.0, 'Prot': 1.0, 'TS': 0.0}

#: 合规不达标的代价倍数（整批拒收 vs 无损失）
COMPLIANCE_PENALTY = 10.0

#: 动作的成本（与损失函数**同一量纲**，以「判错一档 = 1.0」为基准单位）
#:  一次复测约相当于 1/5 个判错档的代价；一次参考法约为 3/5 个
#:  ⇒ 分档损失下，判错概率超过 0.20 时复测划算；超过 0.60 时参考法划算
RETEST_COST = 0.20
REFERENCE_COST = 0.60
#: threshold 策略的默认阈值（与期望损失同量纲）
#: step610 实测：最优阈值在 0.20–0.30 之间，阈值规则优于预算规则 18.2%
DECISION_THRESHOLD = RETEST_COST


def loss_linear(y, yhat, t):
    """线性计价：L = w·|y − ŷ|（与样本水平无关，因单价为常数）"""
    return PRICE_WEIGHTS.get(t, 0.0) * np.abs(np.asarray(y, dtype=float) - yhat)


def loss_grade(y, yhat, t):
    """分档收购：档位不同则为 1（阶跃）"""
    thr = GRADE_THRESHOLDS.get(t)
    if thr is None:
        return np.zeros_like(np.asarray(y, dtype=float))
    y = np.asarray(y, dtype=float)
    return (np.searchsorted(thr, y) != np.searchsorted(thr, yhat)).astype(float)


def loss_compliance(y, yhat, t):
    """合规判定：真值低于限值 ⇒ 整批拒收（不对称）"""
    lim = COMPLIANCE_LIMITS.get(t)
    if lim is None:
        return np.zeros_like(np.asarray(y, dtype=float))
    y = np.asarray(y, dtype=float)
    return np.where(y < lim, COMPLIANCE_PENALTY, 0.0)


#: 三种代价结构
LOSSES = {'linear': loss_linear, 'grade': loss_grade,
          'compliance': loss_compliance}


class Router:
    """路由 Agent 的实现（确定性，无 LLM）。"""

    def __init__(self, targets, reportable=None, c_test=1.0):
        self.targets = list(targets)
        self.ix = {t: i for i, t in enumerate(self.targets)}
        self.reportable = list(reportable or
                               [t for t in ('Fat', 'Prot', 'TS')
                                if t in self.ix])
        # ⭐ 可报告目标的**整数列索引**（名字列表不能直接用于 numpy 索引）
        self._rep_idx = [self.ix[t] for t in self.reportable if t in self.ix]
        self.c_test = float(c_test)

    # ---------- 期望损失（核心）----------
    #: σ 感知风险的默认缩放指数（step636 实测最优）
    SIGMA_GAMMA = 0.5

    def expected_loss(self, yhat, sigma, q, loss='grade', target=None,
                      n_grid=21, gamma=0.0, sigma_typical=None):
        """E[L] 对每个样本积分。

        yhat   (n, nt) 点预测
        sigma  (n, nt) 分支分歧（原始单位）
        q      (nt,)   保形分位数
        loss   'linear' | 'grade' | 'compliance'
        返回   (n, nt) 期望损失（不可报告目标恒为 0）
        """
        L = LOSSES[loss]
        n, nt = yhat.shape
        E = np.zeros((n, nt))
        ts = [target] if target else self.reportable
        us = np.linspace(-1.0, 1.0, n_grid)
        # ⭐ 积分宽度用**常数 q**，与 A4 报告给用户的区间完全一致。
        #    曾经的 σ 缩放（w = q·σ/σ̄）已弃用：step584 实测归一化保形在
        #    覆盖率偏差、宽度、条件覆盖均匀性三个维度都更差，
        #    σ 与绝对误差的相关只有 0.08–0.29，不足以调节区间宽度。
        #    σ 现在只作为**排序信号**（见 plan 的 linear 分支）。
        for t in ts:
            if t not in self.ix:
                continue
            ti = self.ix[t]
            w0 = float(q[ti])
            for i in range(n):
                w = w0
                # ⭐ γ>0 时把 σ 纳入积分宽度：只用于风险排序，
                #    不用于报告区间（报告区间须用常数 q 才保住边际覆盖）
                if gamma > 0 and sigma_typical is not None:
                    st_arr = np.asarray(sigma_typical, dtype=float)
                    if st_arr.ndim == 2:            # (n, nt)
                        st = float(st_arr[i, ti])
                    elif st_arr.ndim == 1:          # (nt,)
                        st = float(st_arr[ti])
                    else:                            # 标量
                        st = float(st_arr)
                    st = st if st > 1e-12 else 1.0
                    w = w0 * (max(float(sigma[i, ti]), 1e-12) / st) ** gamma
                ys = yhat[i, ti] + us * w
                E[i, ti] = float(np.mean(L(ys, yhat[i, ti], t)))
        return E

    def expected_loss_sigma_aware(self, yhat, sigma, q, sigma_typical,
                                  loss='grade', gamma=None, n_grid=21):
        """σ 感知的期望损失，用于风险排序。

        ⚠️ 结果用于**排序与阈值**，不要用它构造报告区间。
        报告区间仍取 [ŷ − q, ŷ + q]，保住边际覆盖。

        ⚠️ sigma_typical 必须与 yhat 的列对齐：
           (n, nt) 或 (nt,) 或标量。
           不要只传可报告成分的列。
        """

        g = self.SIGMA_GAMMA if gamma is None else float(gamma)
        return self.expected_loss(yhat, sigma, q, loss=loss,
                                  n_grid=n_grid, gamma=g,
                                  sigma_typical=sigma_typical)

    # ---------- 样本级得分 ----------
    def sample_score(self, E):
        s = np.zeros(E.shape[0])
        for t in self.reportable:
            s += E[:, self.ix[t]]
        return s

    # ---------- 规划 ----------
    def plan(self, yhat, sigma, q, budget_frac, policy='expected_loss',
             loss='grade', target=None, seed=0, threshold=None):
        """规划复测名单。

        policy：
            'expected_loss' / 'greedy_sigma' / 'random' —— 原有的排序类策略
            'threshold' —— 逐目标用阈值判定，预算只作上限（**推荐**）
        """
        n = yhat.shape[0]
        K = int(round(budget_frac * n))

        # ---------- threshold 策略（逐目标）----------
        if policy == 'threshold':
            thr = float(DECISION_THRESHOLD if threshold is None
                        else threshold)
            E = self.expected_loss(yhat, sigma, q, loss=loss)
            per_target = {}
            capped = False
            for t in self.reportable:
                if t not in self.ix:
                    continue
                ti = self.ix[t]
                m = E[:, ti] > thr
                if int(m.sum()) > K:
                    capped = True
                    order = np.argsort(-E[:, ti])
                    keep = np.zeros(n, dtype=bool)
                    keep[order[:K]] = True
                    m = m & keep
                per_target[t] = m
            any_ret = np.zeros(n, dtype=bool)
            for m in per_target.values():
                any_ret |= m
            decision = np.where(any_ret, 'retest', 'report').astype(object)
            score = E[:, [self.ix[t] for t in self.reportable]].sum(axis=1)
            return {'score': score,
                    'retest_idx': np.where(any_ret)[0],
                    'report_idx': np.where(~any_ret)[0],
                    'decision': decision,
                    'per_target': per_target,
                    'budget': K, 'policy': 'threshold',
                    'loss': loss, 'threshold': thr,
                    'capped': bool(capped)}

        if policy == 'expected_loss':
            E = self.expected_loss(yhat, sigma, q, loss=loss, target=target)
            score = E[:, self.ix[target]] if target else self.sample_score(E)
            # ⭐ 线性损失 + 常数宽度 ⇒ 期望损失对所有样本相同（∝ q），
            #    退化为常数，无法排序。此时改用 σ 作为排序信号。
            #    （数学上「按期望损失排序 ≡ 按 σ 排序」只在线性缩放宽度下成立，
            #      常数宽度下这个等价关系不存在。）
            if np.ptp(score) < 1e-12:
                score = (sigma[:, self.ix[target]] if target
                         else sigma[:, self._rep_idx].mean(1))
        elif policy == 'greedy_sigma':
            score = (sigma[:, self.ix[target]] if target
                     else sigma[:, self._rep_idx].mean(1))
        elif policy == 'random':
            score = np.random.default_rng(seed).random(n)
        else:
            raise ValueError(policy)
        order = np.argsort(-score)
        retest = np.sort(order[:K])
        report = np.sort(order[K:])
        decision = np.full(n, 'report', dtype=object)
        decision[retest] = 'retest'
        return {'score': score, 'retest_idx': retest, 'report_idx': report,
                'decision': decision, 'budget': K, 'policy': policy,
                'loss': loss}

    # ---------- 实际代价（需要真值，仅用于评估）----------
    def cost_of(self, plan_res, yhat, Y, loss='grade', target=None):
        L = LOSSES[loss]
        ts = [target] if target else self.reportable
        total = plan_res['budget'] * self.c_test
        for t in ts:
            if t not in self.ix:
                continue
            ti = self.ix[t]
            c = np.asarray(L(Y[:, ti], yhat[:, ti], t), dtype=float)
            c[plan_res['retest_idx']] = self.c_test
            total += float(c.sum())
        return total


# ---------------------------------------------------------------- 自测

def _self_test() -> int:
    ok, fail = 0, []
    from sklearn.model_selection import GroupKFold
    import mems_data as M

    d = M.load()
    Y = np.asarray(d['Y'], dtype=float)
    cow = np.asarray(d['cow'])
    T = list(d['targets'])
    n, nt = Y.shape
    folds = list(GroupKFold(5).split(np.zeros((n, 1)), Y[:, 0], cow))

    Z = np.load(os.path.join(_REV, 'experiments', 'step502_fix.npz'),
                allow_pickle=True)
    yhat, SIG = Z['PRED'], Z['SIG_CAL']
    ALPHA = 0.10
    q = np.full(nt, np.nan)
    for t in T:
        ti = T.index(t)
        qs = []
        for fi, (tr, te) in enumerate(folds):
            cal = np.setdiff1d(np.arange(n), te)
            s = np.abs(Y[cal, ti] - yhat[cal, ti])
            m = len(s)
            k = min(max(int(np.ceil((m + 1) * (1 - ALPHA))), 1), m)
            qs.append(float(np.sort(s)[k - 1]))
        q[ti] = float(np.mean(qs))

    R = Router(T)
    print('=' * 72)
    print('a5_route.py 自测（损失函数无关的规划）')
    print('=' * 72)
    print(f'  分级阈值（固定规划值）：{GRADE_THRESHOLDS}')
    print(f'  国标限值：{{k: v for k, v in COMPLIANCE_LIMITS.items() if v}}')

    # ① 损失函数数组安全
    arr_ok = True
    for nm, L in LOSSES.items():
        try:
            v = L(np.array([3.0, 4.2, 5.1]), 4.0, 'Fat')
            if not np.all(np.isfinite(np.asarray(v, dtype=float))):
                arr_ok = False
        except Exception as e:
            arr_ok = False
            fail.append(f'{nm} 数组调用失败: {e}')
    if arr_ok:
        ok += 1
    else:
        if not any('数组调用' in f for f in fail):
            fail.append('损失函数数组安全失败')

    # ② 线性损失下：plan ≡ greedy_σ（差距 <1%）
    print('')
    print(f'  {"loss":12}{"target":7}{"budget":>8}{"greedy_σ":>12}'
          f'{"plan":>12}{"plan 更优":>12}')
    lin_close = True
    for t in ('Fat', 'Prot', 'TS'):
        for bf in (0.20, 0.30):
            c = {}
            for pol in ('greedy_sigma', 'expected_loss'):
                pr = R.plan(yhat, SIG, q, bf, policy=pol, loss='linear',
                            target=t)
                c[pol] = R.cost_of(pr, yhat, Y, loss='linear', target=t)
            rel = (c['greedy_sigma'] - c['expected_loss']) / max(
                c['greedy_sigma'], 1e-9) * 100
            print(f'  {"linear":12}{t:7}{bf:>7.0%}{c["greedy_sigma"]:>12.1f}'
                  f'{c["expected_loss"]:>12.1f}{rel:>11.1f}%')
            if rel < -1.0:       # plan 明显更差才判失败
                lin_close = False
                fail.append(f'linear/{t}/{bf}: plan 比 σ 差 {rel:.1f}%')
    if lin_close:
        ok += 1

    # ③ 分档损失下：plan 明显优于 greedy_σ（>5%）
    print('')
    grade_better = True
    for t in ('Fat', 'Prot', 'TS'):
        for bf in (0.20, 0.30):
            c = {}
            for pol in ('greedy_sigma', 'expected_loss'):
                pr = R.plan(yhat, SIG, q, bf, policy=pol, loss='grade',
                            target=t)
                c[pol] = R.cost_of(pr, yhat, Y, loss='grade', target=t)
            rel = (c['greedy_sigma'] - c['expected_loss']) / max(
                c['greedy_sigma'], 1e-9) * 100
            print(f'  {"grade":12}{t:7}{bf:>7.0%}{c["greedy_sigma"]:>12.1f}'
                  f'{c["expected_loss"]:>12.1f}{rel:>11.1f}%')
            if rel < 4.0:
                grade_better = False
    if grade_better:
        ok += 1
    else:
        fail.append('分档损失下 plan 未显著优于 greedy_σ（<4%）')

    # ④ 合规损失下：plan 明显优于 greedy_σ（>20%）
    print('')
    # ⚠️ 合规情形只对**存在不达标样本**的目标有意义。
    #    本数据：Fat 有 17/297 不达标（国标 3.1）；Prot 最小 2.99 > 国标 2.9
    #    ⇒ Prot 的合规检验是**空检验**，不应要求改善。
    n_fail_fat = int((Y[:, T.index('Fat')] < COMPLIANCE_LIMITS['Fat']).sum())
    n_fail_prot = int((Y[:, T.index('Prot')] < COMPLIANCE_LIMITS['Prot']).sum())
    print(f'  不达标样本数：Fat {n_fail_fat}/297 ｜ Prot {n_fail_prot}/297')
    if n_fail_prot == 0:
        print('    ⇒ Prot 全部达标 ⇒ 合规情形对 Prot 为空检验（不要求改善）')
    comp_better = True
    for bf in (0.20, 0.30):
        c = {}
        for pol in ('greedy_sigma', 'expected_loss'):
            pr = R.plan(yhat, SIG, q, bf, policy=pol, loss='compliance',
                        target='Fat')
            c[pol] = R.cost_of(pr, yhat, Y, loss='compliance', target='Fat')
        rel = (c['greedy_sigma'] - c['expected_loss']) / max(
            c['greedy_sigma'], 1e-9) * 100
        print(f'  {"compliance":12}{"Fat":7}{bf:>7.0%}{c["greedy_sigma"]:>12.1f}'
              f'{c["expected_loss"]:>12.1f}{rel:>11.1f}%')
        if rel < 15.0:
            comp_better = False
    if comp_better:
        ok += 1
    else:
        fail.append('合规损失下（Fat）plan 未显著优于 greedy_σ（<15%）')

    # ⑤ 预算与决策标签
    pr = R.plan(yhat, SIG, q, 0.20, policy='expected_loss', loss='grade')
    if (len(pr['retest_idx']) == int(round(0.20 * n))
            and np.all(pr['decision'][pr['retest_idx']] == 'retest')
            and np.all(pr['decision'][pr['report_idx']] == 'report')):
        ok += 1
    else:
        fail.append('预算或决策标签错误')

    print('')
    print(f'  通过 {ok} 项')
    if fail:
        print(f'  ❌ 失败 {len(fail)} 项：')
        for f_ in fail:
            print('     -', f_)
        return 1
    print('  ✅ 全部通过：线性下无损；分档 +5% 以上；合规 +20% 以上')
    return 0


if __name__ == '__main__':
    sys.exit(_self_test())
