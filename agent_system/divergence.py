# -*- coding: utf-8 -*-
"""divergence.py — D3 分歧归因：五个模型分支分歧大时，哪个分支离群

## 任务性质
    A2 的五个分支（b1 / CNN / soft15 / soft40 / group）是**不同模型架构**。
    当它们分歧大（σ 高）时，通常是其中一个分支给出了异常的预测。
    **是哪一个？** 数值判定 ⇒ 规则做。

## 判据
    ① 留一法：把每个分支与其余四分支的中位数比较（离群点不污染参照）
    ② 用 MAD 归一化（稳健）
    ③ 同时考虑该分支在历史上的误差水平（若提供）
    ④ 给出每个分支的偏离分数，排序取最大者

## 与 LLM 的分工
    本模块只做"哪个分支可疑"；建议由 `a9_advice` 的 LLM 通道生成。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np


@dataclass
class BranchSuspect:
    branch: str
    score: float
    deviation: float
    evidence: List[str]

    def as_dict(self) -> Dict:
        return {'branch': self.branch,
                'score': round(float(self.score), 4),
                'deviation': round(float(self.deviation), 4),
                'evidence': list(self.evidence)}


class DivergenceAttributor:
    """分支分歧的成分/分支归因。

    ## 用法
        da = DivergenceAttributor(['b1','CNN','soft15','soft40','group'])
        out = da.attribute(preds={'b1': 4.1, 'CNN': 3.9, ...},
                           branch_rmse={'b1': 0.22, ...})
        # out = {'sigma': 0.11, 'large': True, 'suspects': [...]}
    """

    def __init__(self, branches: Sequence[str],
                 sigma_thr: float = 0.15):
        self.branches = list(branches)
        self.sigma_thr = float(sigma_thr)

    def attribute(self, preds: Dict[str, float],
                  branch_rmse: Optional[Dict[str, float]] = None) -> Dict:
        """归因到最可能离群的分支。"""
        names = [b for b in self.branches if b in preds]
        if len(names) < 3:
            return {'sigma': 0.0, 'large': False, 'suspects': [],
                    'reason': f'可用分支不足（{len(names)} < 3）'}
        v = np.array([float(preds[b]) for b in names], dtype=float)
        sigma = float(v.std())

        rows: List = []
        for i, b in enumerate(names):
            others = np.delete(v, i)
            med = float(np.median(others))
            mad = float(np.median(np.abs(others - med)))
            scale = 1.4826 * mad
            if scale < 1e-9:
                denom = max(abs(med), 1e-6)
                dev = (float(v[i]) - med) / denom * 10.0
            else:
                dev = (float(v[i]) - med) / scale
            ev = [f'{b}: 与其余中位数差 {float(v[i]) - med:+.3f}',
                  f'{b}: 稳健偏差 {dev:+.2f}']
            # 历史误差水平：误差越大的分支，同样的偏离更可疑
            score = abs(dev)
            if branch_rmse and b in branch_rmse:
                r = float(branch_rmse[b])
                score *= (1.0 + r)          # 误差大者更可疑
                ev.append(f'{b}: 历史 RMSE {r:.3f}')
            rows.append((score, b, dev, ev))

        rows.sort(reverse=True, key=lambda x: x[0])
        suspects = [BranchSuspect(branch=b, score=s, deviation=d,
                                  evidence=ev).as_dict()
                    for s, b, d, ev in rows]
        return {'sigma': round(sigma, 6),
                'large': bool(sigma > self.sigma_thr),
                'threshold': self.sigma_thr,
                'suspects': suspects,
                'n_branches': len(names)}

    def as_attribution(self, out: Dict,
                       fault: str = 'branch_outlier') -> Dict:
        """转成 a9_advice 能吃的归因结构。"""
        top = (out.get('suspects') or [{}])[0]
        return {'fault': fault,
                'reason': (f"分支分歧 σ={out.get('sigma')} 超过阈值 "
                           f"{out.get('threshold')}，最可疑分支："
                           f"{top.get('branch')}"),
                'evidence': list(top.get('evidence') or []),
                'branch': top.get('branch'),
                'confidence': 0.6 if out.get('large') else 0.3}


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

    BR = ['b1', 'CNN', 'soft15', 'soft40', 'group']
    da = DivergenceAttributor(BR, sigma_thr=0.05)

    # ① 正常分歧：五个都接近
    same = {b: 4.00 + 0.01 * i for i, b in enumerate(BR)}
    o1 = da.attribute(same)
    chk('正常分歧不标记', o1['large'] is False)
    chk('σ 很小', o1['sigma'] < 0.02)

    # ② 一个分支离群（group 偏高）
    out1 = dict(same)
    out1['group'] = 4.60
    o2 = da.attribute(out1)
    chk('离群被标记', o2['large'] is True)
    chk('定位到 group', o2['suspects'][0]['branch'] == 'group')
    chk('离群分支偏差为正', o2['suspects'][0]['deviation'] > 0)

    # ③ 另一个分支离群（CNN 偏低）
    out2 = dict(same)
    out2['CNN'] = 3.40
    o3 = da.attribute(out2)
    chk('定位到 CNN', o3['suspects'][0]['branch'] == 'CNN')
    chk('偏低时偏差为负', o3['suspects'][0]['deviation'] < 0)

    # ④ 历史误差加权：误差大的分支更可疑
    tie = dict(same)
    tie['b1'] = 4.30
    tie['soft40'] = 4.30          # 两个同样偏离
    o4 = da.attribute(tie, branch_rmse={'b1': 0.30, 'soft40': 0.10})
    chk('历史误差大的更可疑', o4['suspects'][0]['branch'] == 'b1')
    chk('历史 RMSE 出现在证据里',
        any('RMSE' in e for e in o4['suspects'][0]['evidence']))

    # ⑤ 分支不足
    o5 = da.attribute({'b1': 4.0, 'CNN': 4.1})
    chk('分支不足时不归因', o5['suspects'] == [] and 'reason' in o5)

    # ⑥ 全部相同的极端情形（MAD=0）
    flat = {b: 4.0 for b in BR}
    o6 = da.attribute(flat)
    chk('全同不崩溃', o6['sigma'] == 0.0 and len(o6['suspects']) == 5)

    # ⑦ 转归因结构
    att = da.as_attribution(o2)
    chk('归因含 fault', att['fault'] == 'branch_outlier')
    chk('归因含分支', att['branch'] == 'group')
    chk('归因含证据', len(att['evidence']) > 0)

    # ⑧ 确定性
    chk('结果确定', da.attribute(out1)['suspects'] == o2['suspects'])

    print('=' * 74)
    print('divergence.py 自测')
    print('=' * 74)
    print(f'  通过 {ok} 项 ｜ 失败 {len(fail)}')
    for f in fail:
        print(f'    ❌ {f}')
    if not fail:
        print('  留一法定位 ｜ 历史误差加权 ｜ 分支不足可退 ｜ 全同不崩 ｜ 确定')
    return 0 if not fail else 1


if __name__ == '__main__':
    raise SystemExit(_self_test())
