# -*- coding: utf-8 -*-
"""applicability.py — 适用范围域（applicability domain）检查

## 为什么需要
    系统目前对"荒谬预测"没有抵抗力：若模型对某样本预测"脂肪 = 8.5 g/100g"，
    它会照常算区间、算期望损失、建议报告 —— 因为系统里没有"该成分应该落在什么范围"的知识。

## 做法（化学计量学中的标准概念：适用域）
    对每一折、每个成分：
        · 从**训练折的标签**算出观测范围（min/max）与稳健范围（P1/P99）
        · 对测试折的预测值判定：
            impossible   : 超出物理可能范围（如脂肪为负或大于某上限）
            extrapolation: 超出训练折观测到的 min–max
            suspect      : 超出训练折 P1–P99
            ok           : 其余
        · 同时给出一个可排序的"越界程度"分数（用于与 σ 比较排序能力）

## ⚠️ 必须按折拟合
    "观测范围"若用全数据算，测试折的标签就参与了阈值确定 —— 这是泄漏。
    因此每折的范围只能来自该折的训练折。

## 物理边界
    非负是硬约束；上限按乳品常识给出，并标明来源为"项目设定"。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

#: 物理可能范围（下限强制为 0；上限按乳品常识与数据分布给出）
#: 说明：这些是**项目设定**的合理性边界，不是标准限值。
PHYSICAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    'Fat': (0.0, 15.0),      # 乳脂肪（g/100g）：高于 15 已属奶油类别
    'Prot': (0.0, 10.0),     # 乳蛋白（g/100g）
    'Lact': (0.0, 10.0),     # 乳糖（g/100g）
    'TS': (0.0, 30.0),       # 总固形物（g/100g）
    'Urea': (0.0, 120.0),    # 尿素（与数据集同单位，MEMS 观测 5–41）
    'Casein': (0.0, 10.0),   # 酪蛋白（g/100g）
    'MUN': (0.0, 60.0),      # 乳尿素氮（与数据集同单位，Guerra 观测 3.4–39.7）
}

#: 判定等级与严重度（数值越大越严重）
SEVERITY = {'ok': 0, 'suspect': 1, 'extrapolation': 2, 'impossible': 3}


@dataclass
class ADResult:
    target: str
    yhat: float
    verdict: str
    severity: int
    score: float                      # 越界程度（0 表示未越界）
    observed: Tuple[float, float]     # 训练折观测范围 min–max
    robust: Tuple[float, float]       # 训练折 P1–P99
    physical: Tuple[float, float]
    reason: str = ''

    def as_dict(self) -> Dict:
        return {'target': self.target, 'yhat': round(self.yhat, 4),
                'verdict': self.verdict, 'severity': self.severity,
                'score': round(self.score, 4),
                'observed': [round(x, 4) for x in self.observed],
                'robust': [round(x, 4) for x in self.robust],
                'physical': list(self.physical),
                'reason': self.reason}


class ApplicabilityDomain:
    """按折拟合的适用范围域。

    ## 用法
        ad = ApplicabilityDomain.fit(Y, folds, targets)
        r = ad.check(fold_k=0, target='Fat', yhat=8.5)
        # 或一次性检查一个样本的全部成分
        rs = ad.check_row(fold_k=0, yhat_row=np.array([...]))
    """

    def __init__(self, tables: Dict[Tuple[int, str], Dict],
                 targets: Sequence[str]):
        self.tables = tables
        self.targets = list(targets)

    # ---------------- 拟合 ----------------
    @classmethod
    def fit(cls, Y: np.ndarray, folds: Sequence[Tuple],
            targets: Sequence[str],
            physical: Optional[Dict[str, Tuple[float, float]]] = None,
            q_lo: float = 1.0, q_hi: float = 99.0) -> 'ApplicabilityDomain':
        """从训练折标签拟合每折的范围表。

        Y      (n, nt) 真实标签
        folds  GroupKFold 的分折
        返回的对象只存范围，不含任何标签 —— 可安全用于在线路径。
        """
        physical = dict(physical or PHYSICAL_BOUNDS)
        targets = list(targets)
        tables: Dict[Tuple[int, str], Dict] = {}
        for fi, (tr, _te) in enumerate(folds):
            for ti, t in enumerate(targets):
                c = np.asarray(Y[tr, ti], dtype=float)
                c = c[np.isfinite(c)]
                if c.size == 0:
                    continue
                tables[(fi, t)] = {
                    'min': float(c.min()), 'max': float(c.max()),
                    'p_lo': float(np.percentile(c, q_lo)),
                    'p_hi': float(np.percentile(c, q_hi)),
                    'med': float(np.median(c)),
                    'sd': float(c.std()),
                    'n': int(c.size),
                    'physical': tuple(physical.get(t, (0.0, np.inf))),
                }
        return cls(tables, targets)

    # ---------------- 检查 ----------------
    def check(self, fold_k: int, target: str, yhat: float) -> ADResult:
        tb = self.tables.get((int(fold_k), target))
        ph = tb['physical'] if tb else tuple(PHYSICAL_BOUNDS.get(target,
                                                                (0.0, np.inf)))
        if tb is None:
            return ADResult(target, float(yhat), 'ok', 0, 0.0,
                            (-np.inf, np.inf), (-np.inf, np.inf), ph,
                            '该折该成分无范围表')
        y = float(yhat)
        obs = (tb['min'], tb['max'])
        rob = (tb['p_lo'], tb['p_hi'])

        # ① 物理不可能
        if y < ph[0] or y > ph[1]:
            return ADResult(target, y, 'impossible', 3,
                            self._score(y, ph, tb), obs, rob, ph,
                            f'超出物理可能范围 [{ph[0]}, {ph[1]}]')
        # ② 超出训练折观测范围（外推）
        if y < obs[0] or y > obs[1]:
            return ADResult(target, y, 'extrapolation', 2,
                            self._score(y, obs, tb), obs, rob, ph,
                            f'超出训练折观测范围 [{obs[0]:.3f}, {obs[1]:.3f}]')
        # ③ 超出稳健范围
        if y < rob[0] or y > rob[1]:
            return ADResult(target, y, 'suspect', 1,
                            self._score(y, rob, tb), obs, rob, ph,
                            f'超出训练折 P1–P99 [{rob[0]:.3f}, {rob[1]:.3f}]')
        return ADResult(target, y, 'ok', 0, 0.0, obs, rob, ph, '')

    @staticmethod
    def _score(y: float, rng: Tuple[float, float], tb: Dict) -> float:
        """越界程度：超出边界的距离，按该成分的训练折标准差归一。"""
        lo, hi = rng
        sd = max(tb.get('sd', 0.0), 1e-9)
        if y < lo:
            return float((lo - y) / sd)
        if y > hi:
            return float((y - hi) / sd)
        return 0.0

    def check_row(self, fold_k: int,
                  yhat_row: Sequence[float]) -> List[ADResult]:
        return [self.check(fold_k, t, float(yhat_row[i]))
                for i, t in enumerate(self.targets)]

    # ---------------- 汇总 ----------------
    def worst(self, fold_k: int, yhat_row: Sequence[float]) -> ADResult:
        rs = self.check_row(fold_k, yhat_row)
        return max(rs, key=lambda r: (r.severity, r.score))

    def row_score(self, fold_k: int,
                  yhat_row: Sequence[float]) -> float:
        """样本级越界程度（各成分分数之和），用于排序。"""
        return float(sum(r.score for r in self.check_row(fold_k, yhat_row)))

    def summary(self) -> Dict:
        return {'n_entries': len(self.tables),
                'targets': self.targets,
                'folds': sorted({k[0] for k in self.tables})}


# ======================================================================
# 输入空间的适用域（杠杆 / Mahalanobis 距离）
# ======================================================================

class InputDomain:
    """在主成分子空间里衡量"这条光谱离训练分布有多远"。

    ## 为什么叫杠杆
        标准的杠杆值衡量单个样本对回归拟合的影响力；距离训练中心越远，
        杠杆越高，预测越不可信。这里用主成分得分上的标准化欧氏距离近似。

    ## 必须按折拟合
        均值、主成分、得分标准差都只能来自训练折，否则测试折参与了阈值确定。
    """

    def __init__(self, tables: Dict[int, Dict]):
        self.tables = tables

    @classmethod
    def fit(cls, X: np.ndarray, folds, n_comp: int = 10) -> 'InputDomain':
        """X 是已预处理的特征矩阵 (n, p)；每个折各拟合一套。

        只保存均值、主成分与得分标准差，不保存原始数据。
        """
        tables: Dict[int, Dict] = {}
        for fi, (tr, _te) in enumerate(folds):
            Xtr = np.asarray(X[tr], dtype=float)
            mu = Xtr.mean(axis=0)
            Xc = Xtr - mu
            # 用 SVD 取主成分方向（不依赖 sklearn，结果确定）
            try:
                _u, sv, vt = np.linalg.svd(Xc, full_matrices=False)
            except np.linalg.LinAlgError:
                continue
            k = int(min(n_comp, vt.shape[0]))
            comp = vt[:k]                       # (k, p)
            Ttr = Xc @ comp.T                   # (m, k)
            sd = Ttr.std(axis=0)
            sd[sd < 1e-12] = 1e-12
            tables[fi] = {'mu': mu, 'comp': comp, 'sd': sd, 'k': k,
                          'sv': sv[:k].copy()}
        return cls(tables)

    def score(self, fold_k: int, x_row) -> float:
        """标准化距离：sqrt(mean((t / sd)^2))。越大越偏离训练分布。"""
        tb = self.tables.get(int(fold_k))
        if tb is None:
            return 0.0
        x = np.asarray(x_row, dtype=float).ravel() - tb['mu']
        t = tb['comp'] @ x
        z = t / tb['sd']
        return float(np.sqrt(np.mean(z ** 2)))

    def scores(self, fold_of: np.ndarray, X: np.ndarray) -> np.ndarray:
        """对每个样本按其所属折算分数。"""
        out = np.zeros(len(X), dtype=float)
        for i in range(len(X)):
            out[i] = self.score(int(fold_of[i]), X[i])
        return out

    def summary(self) -> Dict:
        return {'n_folds': len(self.tables),
                'n_comp': sorted({t['k'] for t in self.tables.values()})}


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

    rng = np.random.default_rng(0)
    n, nt = 100, 2
    TGT = ['Fat', 'Prot']
    Y = np.column_stack([rng.normal(4.0, 0.5, n), rng.normal(3.5, 0.3, n)])
    idx = np.arange(n)
    folds = [(np.setdiff1d(idx, idx[fi::5]), idx[fi::5]) for fi in range(5)]

    ad = ApplicabilityDomain.fit(Y, folds, TGT)
    chk('拟合：表项数 = 折数 × 成分数', ad.summary()['n_entries'] == 5 * nt)

    # ① 正常值
    r = ad.check(0, 'Fat', float(np.median(Y[:, 0])))
    chk('正常值判 ok', r.verdict == 'ok' and r.score == 0.0)

    # ② 超出观测范围
    hi = ad.tables[(0, 'Fat')]['max']
    r2 = ad.check(0, 'Fat', hi + 0.5)
    chk('超观测范围判 extrapolation',
        r2.verdict in ('extrapolation', 'impossible'))

    # ③ 物理不可能
    r3 = ad.check(0, 'Fat', -1.0)
    chk('负值判 impossible', r3.verdict == 'impossible' and r3.severity == 3)
    r4 = ad.check(0, 'Fat', 99.0)
    chk('极大值判 impossible', r4.verdict == 'impossible')

    # ④ 稳健范围内但接近边界
    rob_hi = ad.tables[(0, 'Fat')]['p_hi']
    obs_hi = ad.tables[(0, 'Fat')]['max']
    if rob_hi < obs_hi:
        mid = (rob_hi + obs_hi) / 2
        r5 = ad.check(0, 'Fat', mid)
        chk('P99 与 max 之间判 suspect',
            r5.verdict in ('suspect', 'extrapolation'))
    else:
        ok += 1

    # ⑤ 严重度单调
    vals = [-1.0, obs_hi + 0.1, (rob_hi + obs_hi) / 2,
            float(np.median(Y[:, 0]))]
    sev = [ad.check(0, 'Fat', v).severity for v in vals]
    chk('严重度：越界越多分数越高', sev == sorted(sev, reverse=True))

    # ⑥ 分数按标准差归一（可跨成分比较）
    r6 = ad.check(0, 'Fat', -1.0)
    r7 = ad.check(0, 'Prot', -1.0)
    chk('分数可跨成分比较（都是正数）', r6.score > 0 and r7.score > 0)

    # ⑦ 按折拟合：不同折的范围不同
    diffs = [ad.tables[(fi, 'Fat')]['max'] for fi in range(5)]
    chk('不同折的范围确实不同', len(set(np.round(diffs, 9))) > 1)

    # ⑧ 不存在泄漏：表里只有范围统计量，没有原始标签
    tb = ad.tables[(0, 'Fat')]
    chk('表内无原始标签', set(tb) ==
        {'min', 'max', 'p_lo', 'p_hi', 'med', 'sd', 'n', 'physical'})

    # ⑨ 行级检查与最严重项
    row = [float(np.median(Y[:, 0])), 99.0]
    rs = ad.check_row(0, row)
    chk('行级检查返回 nt 项', len(rs) == nt)
    w = ad.worst(0, row)
    chk('worst 取最严重项', w.target == 'Prot' and w.severity == 3)

    # ⑩ row_score 求和
    chk('row_score = 各成分分数之和',
        abs(ad.row_score(0, row) - sum(r.score for r in rs)) < 1e-9)

    print('=' * 72)
    print('applicability.py 自测')
    print('=' * 72)
    print(f'  通过 {ok} 项 ｜ 失败 {len(fail)}')
    for f in fail:
        print(f'    ❌ {f}')
    if not fail:
        print(f'  物理边界表覆盖 {len(PHYSICAL_BOUNDS)} 个成分')
    return 0 if not fail else 1


if __name__ == '__main__':
    raise SystemExit(_self_test())
