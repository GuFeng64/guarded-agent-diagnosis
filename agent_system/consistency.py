# -*- coding: utf-8 -*-
"""consistency.py — 批次一致性复核（第 3 步）

## 依据
    AGENT_CHARTER.md 7.2 ③：缺口 G-D（逐样本独立决策）
    问题：同一批次内近似相同的样本可能得到不同处置，实验室审计视为硬伤。

## 判据（确定性）
    两个样本在同一成分上**区间重叠** ⇒ 统计上无法区分它们的真值
    ⇒ 应当得到相同的处置。若不同 ⇒ 不一致。

## 硬约束（章程 7.2 ③）
    复核**只标记与升级，不直接改动作**。
    直接改会破坏"谁提议、谁批准"的责任链。

## 降低不一致的正当手段
    不改动作，而是改**排序输入**：把重叠样本作为一组，用组内最大分数代表全组
    （保守优先），使它们排在预算的同一侧。
    这样"预算裁剪"这个唯一位于决策链路末端的环节会自然给出一致的处置。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

#: 降不一致时判定"预测值几乎相同"的阈值（相对该成分半宽）
#: ⚠️ 比"区间重叠"（|Δŷ| < 2q）严格得多：后者会把预测值集中的样本并成一组，
#:    组内取最大后全体分数相同，排序能力丢失
GROUP_DYHAT_FRAC = 0.5
#: 单组规模上限（相对批大小）；超过则跳过该组，宁可少干预
MAX_GROUP_FRAC = 0.10


@dataclass
class Inconsistency:
    target: str
    i: int
    j: int
    action_i: str
    action_j: str
    overlap: float           # 区间重叠长度
    d_yhat: float            # 预测值差
    q: float                 # 该成分半宽

    def as_dict(self) -> Dict:
        return {'target': self.target, 'i': int(self.i), 'j': int(self.j),
                'action_i': self.action_i, 'action_j': self.action_j,
                'overlap': round(float(self.overlap), 4),
                'd_yhat': round(float(self.d_yhat), 4),
                'q': round(float(self.q), 4)}


@dataclass
class Upgrade:
    """一条升级记录（C3 要求可追溯）。"""
    samples: List[int]
    reason: str
    tiers_before: List[str] = field(default_factory=list)
    tiers_after: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict:
        return {'samples': [int(x) for x in self.samples],
                'reason': self.reason,
                'tiers_before': list(self.tiers_before),
                'tiers_after': list(self.tiers_after)}


# ======================================================================
# 一、检出
# ======================================================================

def interval_overlap(lo1: float, hi1: float,
                     lo2: float, hi2: float) -> float:
    """区间重叠长度（不重叠返回 0）。"""
    return float(max(0.0, min(hi1, hi2) - max(lo1, lo2)))


def find_inconsistencies(yhat: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                         actions: Sequence[str],
                         targets: Sequence[str],
                         reportable: Sequence[str],
                         mode: str = 'dyhat',
                         dyhat_frac: float = GROUP_DYHAT_FRAC,
                         min_overlap_frac: float = 0.5
                         ) -> List[Inconsistency]:
    """找出"两个样本几乎不可区分但处置不同"的对。

    mode：
        'dyhat'   —— |Δŷ| < dyhat_frac × q，用于**可操作的**一致性检查（默认）
        'overlap' —— 区间重叠，用于**审计口径**（比 dyhat 宽得多）

    ⚠️ 为什么默认用 dyhat：区间是常数宽度 ±q，'overlap' 在批次硬切分下
       会把绝大多数样本卷入（实测 MEMS 上 95.3%），失去区分力。
    """
    rep = [t for t in reportable if t in targets]
    out: List[Inconsistency] = []
    n = len(actions)
    targets_l = list(targets)
    yhat = np.asarray(yhat, dtype=float)
    lo_a = np.asarray(lo, dtype=float)
    hi_a = np.asarray(hi, dtype=float)
    for t in rep:
        ti = targets_l.index(t)
        q = float(np.mean(hi_a[:, ti] - lo_a[:, ti])) / 2.0
        if not np.isfinite(q) or q <= 0:
            continue
        dyn_thr = float(dyhat_frac) * q
        for i2 in range(n):
            for j2 in range(i2 + 1, n):
                if actions[i2] == actions[j2]:
                    continue
                dy = abs(float(yhat[i2, ti]) - float(yhat[j2, ti]))
                if mode == 'dyhat':
                    if dy >= dyn_thr:
                        continue
                    ov = max(0.0, min(float(hi_a[i2, ti]), float(hi_a[j2, ti]))
                             - max(float(lo_a[i2, ti]), float(lo_a[j2, ti])))
                else:
                    ov = max(0.0, min(float(hi_a[i2, ti]), float(hi_a[j2, ti]))
                             - max(float(lo_a[i2, ti]), float(lo_a[j2, ti])))
                    if ov <= 0:
                        continue
                    half_min = min(float(hi_a[i2, ti] - lo_a[i2, ti]),
                                   float(hi_a[j2, ti] - lo_a[j2, ti])) / 2.0
                    if half_min <= 0 or ov / half_min < min_overlap_frac:
                        continue
                out.append(Inconsistency(
                    target=t, i=i2, j=j2,
                    action_i=str(actions[i2]), action_j=str(actions[j2]),
                    overlap=ov, d_yhat=dy, q=q))
    return out


def count_inconsistent_samples(incs: Sequence[Inconsistency]) -> int:
    """涉及不一致的**不同样本**数。"""
    s = set()
    for r in incs:
        s.add(r.i)
        s.add(r.j)
    return len(s)


# ======================================================================
# 二、降不一致：组内保守排序
# ======================================================================

def group_conservative_scores(lo: np.ndarray, hi: np.ndarray,
                              scores: np.ndarray,
                              targets: Sequence[str],
                              reportable: Sequence[str],
                              dyhat_frac: float = GROUP_DYHAT_FRAC,
                              max_group_frac: float = MAX_GROUP_FRAC
                              ) -> np.ndarray:
    """把"预测值几乎相同"的样本连成组，组内每样本取组内**最大**分数。

    设计要点：

    ① **不用"区间重叠"判同组**
       区间是常数宽度 ±q，任意两样本只要 |Δŷ| < 2q 就重叠。
       在预测值集中的成分上，这会把全批并成一组，组内取最大后
       所有样本分数相同 ⇒ 排序能力完全丢失（自测已复现）。
       因此干预时改用 |Δŷ| < dyhat_frac × q。

    ② **加分组规模上限**
       单组超过 max_group_frac × n 时跳过该组。宁可少干预，
       也不能为了消除不一致而毁掉排序。

    ③ **只改排序输入，不改动作**
       动作最终仍由既有的预算裁剪环节决定，责任链不被破坏。

    返回新的分数数组（长度 n）。
    """
    rep = [t for t in reportable if t in targets]
    n = len(scores)
    out = np.asarray(scores, dtype=float).copy()
    if n == 0:
        return out
    max_size = max(2, int(np.floor(max_group_frac * n)))
    centers_all = (np.asarray(lo, dtype=float) + np.asarray(hi, dtype=float)) / 2.0

    for t in rep:
        ti = list(targets).index(t)
        q = float(np.mean(np.asarray(hi[:, ti], dtype=float)
                          - np.asarray(lo[:, ti], dtype=float))) / 2.0
        if not np.isfinite(q) or q <= 0:
            continue
        thresh = float(dyhat_frac) * q
        centers = centers_all[:, ti]

        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a in range(n):
            for b in range(a + 1, n):
                if abs(float(centers[a]) - float(centers[b])) < thresh:
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[rb] = ra

        groups: Dict[int, List[int]] = {}
        for k in range(n):
            groups.setdefault(find(k), []).append(k)

        for g in groups.values():
            if len(g) < 2 or len(g) > max_size:
                continue
            mx = max(float(scores[k]) for k in g)
            for k in g:
                if mx > out[k]:
                    out[k] = mx
    return out


# ======================================================================
# 四、复测集闭包化（一致性要求的正解）
# ======================================================================

def close_retest_set(yhat: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                     retest_mask: Sequence[bool],
                     targets: Sequence[str],
                     reportable: Sequence[str],
                     dyhat_frac: float = GROUP_DYHAT_FRAC,
                     max_rounds: int = 10) -> Dict:
    """把复测集在"几乎不可区分"关系下取闭包。

    ## 为什么这是正解
        批次处置是硬配额切分，"相似样本分居切分线两侧"是切分的必然产物。
        调排序只能搬边界，不能消除边界。
        闭包化则直接保证：一旦某样本复测，所有与它几乎不可区分的样本都复测。
        ⇒ 不一致恒为 0，代价是复测名额可能超预算。

    ## 返回
        retest_mask  闭包后的掩码
        n_added      新增复测数
        over_budget  超出原预算的数量
        rounds       迭代轮数（关系传递需要迭代到不动点）
    """
    n = len(retest_mask)
    mask = np.asarray(retest_mask, dtype=bool).copy()
    rep = [t for t in reportable if t in targets]
    targets_l = list(targets)
    yhat_a = np.asarray(yhat, dtype=float)
    lo_a = np.asarray(lo, dtype=float)
    hi_a = np.asarray(hi, dtype=float)
    n0 = int(mask.sum())
    rounds = 0
    for _ in range(max_rounds):
        rounds += 1
        changed = False
        for t in rep:
            ti = targets_l.index(t)
            q = float(np.mean(hi_a[:, ti] - lo_a[:, ti])) / 2.0
            if not np.isfinite(q) or q <= 0:
                continue
            thr = float(dyhat_frac) * q
            idx_ret = np.where(mask)[0]
            idx_rep = np.where(~mask)[0]
            if idx_ret.size == 0 or idx_rep.size == 0:
                continue
            for a in idx_ret:
                d = np.abs(yhat_a[idx_rep, ti] - yhat_a[a, ti])
                hit = idx_rep[d < thr]
                if hit.size:
                    mask[hit] = True
                    changed = True
        if not changed:
            break
    n1 = int(mask.sum())
    return {'retest_mask': mask, 'n_added': n1 - n0,
            'over_budget': n1 - n0, 'rounds': rounds,
            'n_retest': n1}


# ======================================================================
# 五、按**光谱**定义"不可区分"（推荐口径）
# ======================================================================

#: 近重复阈值：距离 < 同组样本对距离中位数 × 该倍数
#: 依据 step597：0.05–0.30 时最大连通分量 ≤6.4%（闭包安全）；
#: 0.50 时最大分量达 88.9%（会炸预算，不可用）
SPECTRAL_FRAC = 0.20


def spectral_distance(X: np.ndarray) -> np.ndarray:
    """两条光谱之间的归一化欧氏距离矩阵。

    X 应为**同一批次、已预处理**（如逐视图 SNV 后拼接）的特征矩阵。
    距离除以 sqrt(维数)，使其与量纲无关。
    """
    A = np.asarray(X, dtype=float)
    n = A.shape[0]
    d = np.sqrt(np.maximum(
        ((A[:, None, :] - A[None, :, :]) ** 2).sum(-1), 0.0)) / np.sqrt(A.shape[1])
    np.fill_diagonal(d, 0.0)
    return d


def spectral_threshold(D: np.ndarray, groups: Optional[Sequence] = None,
                       frac: float = SPECTRAL_FRAC) -> float:
    """由数据定阈值：距离 < 组内距离中位数 × frac 视为近重复。

    `groups` 可选（如同一头牛的编号）；提供时只用同组样本对定尺度，
    否则用全体上三角。
    """
    n = D.shape[0]
    if groups is not None:
        g = np.asarray(groups)
        same = (g[:, None] == g[None, :])
        np.fill_diagonal(same, False)
        vals = D[same]
    else:
        iu = np.triu_indices(n, 1)
        vals = D[iu]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0
    return float(np.median(vals)) * float(frac)


def find_inconsistencies_spectral(D: np.ndarray, thr: float,
                                  actions: Sequence[str],
                                  n_targets: Optional[int] = None
                                  ) -> List[Inconsistency]:
    """按光谱近重复检出"不可区分但处置不同"的样本对。

    n_targets 仅为兼容 Inconsistency 的字段；光谱口径不区分目标，
    因此 target 记为 'all'。
    """
    n = len(actions)
    out: List[Inconsistency] = []
    for i in range(n):
        for j in range(i + 1, n):
            if actions[i] == actions[j]:
                continue
            if D[i, j] < thr:
                out.append(Inconsistency(
                    target='all', i=i, j=j,
                    action_i=str(actions[i]), action_j=str(actions[j]),
                    overlap=0.0, d_yhat=float(D[i, j]), q=float(thr)))
    return out


def close_retest_set_spectral(D: np.ndarray, thr: float,
                              retest_mask: Sequence[bool],
                              max_rounds: int = 10) -> Dict:
    """按光谱近重复关系取复测集闭包（不一致按定义降为 0）。

    返回与 close_retest_set 同构的字典。
    """
    mask = np.asarray(retest_mask, dtype=bool).copy()
    n0 = int(mask.sum())
    rounds = 0
    for _ in range(max_rounds):
        rounds += 1
        idx_ret = np.where(mask)[0]
        idx_rep = np.where(~mask)[0]
        if idx_ret.size == 0 or idx_rep.size == 0:
            break
        sub = D[np.ix_(idx_ret, idx_rep)]
        hit_local = (sub < thr).any(axis=0)
        if not hit_local.any():
            break
        mask[idx_rep[hit_local]] = True
    n1 = int(mask.sum())
    return {'retest_mask': mask, 'n_added': n1 - n0,
            'over_budget': n1 - n0, 'rounds': rounds, 'n_retest': n1}


def largest_component(D: np.ndarray, thr: float) -> int:
    """近重复关系的最大连通分量大小（评估闭包是否安全）。"""
    n = D.shape[0]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a in range(n):
        for b in range(a + 1, n):
            if D[a, b] < thr:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra
    comp: Dict[int, int] = {}
    for k in range(n):
        r = find(k)
        comp[r] = comp.get(r, 0) + 1
    return max(comp.values()) if comp else 0


# ======================================================================
# 三、升级记录（C3）
# ======================================================================

def plan_upgrades(incs: Sequence[Inconsistency],
                  tiers: Sequence[str]) -> List[Upgrade]:
    """对每一对不一致生成升级记录：两者都升到 hard（若尚未是）。

    只生成记录，不修改 tiers。
    """
    out: List[Upgrade] = []
    for r in incs:
        tgt = 'hard'
        before = [str(tiers[r.i]), str(tiers[r.j])]
        after = [tgt if x != 'hard' else x for x in before]
        if after == before:
            continue
        out.append(Upgrade(
            samples=[r.i, r.j],
            reason=(f'{r.target} 区间重叠 {r.overlap:.4f}'
                    f'（半宽 {r.q:.4f}）但处置不同'
                    f'（{r.action_i} vs {r.action_j}）'),
            tiers_before=before, tiers_after=after))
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

    T = ['Fat', 'Prot', 'Lact', 'TS', 'Urea']
    REP = ['Fat', 'Prot', 'TS']
    n = 6
    yhat = np.zeros((n, 5))
    q = np.array([0.15, 0.06, 0.08, 0.17, 4.0])
    yhat[:, 0] = [4.20, 4.21, 4.90, 4.25, 4.80, 4.85]
    yhat[:, 1] = [3.40, 3.41, 3.90, 3.45, 3.85, 3.88]   # 不能用全零
    yhat[:, 3] = [13.0, 13.1, 15.2, 13.3, 15.0, 15.1]
    lo = yhat - q
    hi = yhat + q
    acts = ['report', 'retest', 'report', 'report', 'retest', 'report']

    # ① 检出：样本 0/1 重叠且动作不同 ⇒ 应检出
    incs = find_inconsistencies(yhat, lo, hi, acts, T, REP)
    pairs = {(r.i, r.j) for r in incs}
    chk('检出重叠且动作不同的对', (0, 1) in pairs)
    chk('动作相同的重叠对不报', (2, 3) not in pairs or acts[2] != acts[3])
    chk('不重叠的对不报', (0, 2) not in pairs)

    # ② 涉及样本数
    chk('涉及样本数计正确',
        count_inconsistent_samples(incs) == len({x for p in pairs for x in p}))

    # ③ 组内保守排序：重叠样本分数一致（取组内最大）
    scores = np.array([0.1, 0.9, 0.2, 0.15, 0.3, 0.25])
    new = group_conservative_scores(lo, hi, scores, T, REP)
    chk('重叠样本分数被抬到组内最大',
        abs(new[0] - max(scores[0], scores[1])) < 1e-9)
    chk('非重叠样本分数不变',
        abs(new[2] - scores[2]) < 1e-9)
    chk('保守：分数只会升不会降', all(new >= scores - 1e-12))

    # ④ 保守排序后不一致应减少
    def acts_from(sc, budget=3):
        order = np.argsort(-sc)
        a = np.array(['report'] * n, dtype=object)
        a[order[:budget]] = 'retest'
        return list(a)
    before = find_inconsistencies(yhat, lo, hi, acts_from(scores), T, REP)
    after = find_inconsistencies(yhat, lo, hi, acts_from(new), T, REP)
    chk('保守排序后不一致数不增加', len(after) <= len(before))

    # ⑤ 升级记录：只生成记录，不改 tiers
    tiers = ['easy'] * n
    ups = plan_upgrades(incs, tiers)
    chk('升级记录数量与不一致对一致', len(ups) == len(incs))
    chk('升级记录含前后档位',
        all(len(u.tiers_before) == 2 and len(u.tiers_after) == 2 for u in ups))
    chk('升级目标为 hard',
        all(all(x == 'hard' for x in u.tiers_after) for u in ups))
    chk('tiers 本身未被修改', tiers == ['easy'] * n)

    # ⑥ 已是 hard 的样本不重复升级
    tiers2 = ['hard', 'hard', 'easy', 'easy', 'easy', 'easy']
    ups2 = plan_upgrades([r for r in incs if {r.i, r.j} == {0, 1}], tiers2)
    chk('已 hard 的不产生升级记录', len(ups2) == 0)

    # ⑦ 无重叠（半宽极小）⇒ 不误报
    lo2, hi2 = yhat.copy() - 1e-9, yhat.copy() + 1e-9
    inc2 = find_inconsistencies(yhat, lo2, hi2, acts, T, REP)
    chk('半宽极小时不误报', len(inc2) == 0)

    # ⑧ 只看可报告成分
    yhat3 = yhat.copy()
    acts3 = list(acts)
    inc3 = find_inconsistencies(yhat3, lo, hi, acts3, T, ['Fat'])
    chk('只检查可报告成分',
        all(r.target == 'Fat' for r in inc3))

    print('=' * 72)
    print('consistency.py 自测')
    print('=' * 72)
    print(f'  通过 {ok} 项 ｜ 失败 {len(fail)}')
    for f in fail:
        print(f'    ❌ {f}')
    if not fail:
        print('  检出：区间重叠且动作不同 ｜ 降不一致：组内保守排序 ｜ 升级：只记录')
    return 0 if not fail else 1


if __name__ == '__main__':
    raise SystemExit(_self_test())
