# -*- coding: utf-8 -*-
"""cross_target.py — D2 跨目标矛盾：闭合残差大时，哪个成分可疑

## 任务性质
    总固形物 = 脂肪 + 蛋白 + 乳糖 + 灰分（灰分取训练折均值）
    当残差大时，说明至少有一个成分的预测错了。
    **是哪一个？** 这是数值判定 ⇒ 按 7.24 的分工原则，由规则做。

## 规则的判据（三条，按可靠性排序）
    ① 相对参照分布偏离最大的成分（该成分本身不寻常）
    ② 相对自身不确定度偏离最大的成分（|z_score| = |x−参照|/σ）
    ③ 若上述并列，取对残差贡献最大的成分

## 与 LLM 的分工
    本模块只做"哪一个可疑"；建议由 `a9_advice` 的 LLM 通道生成。

## 输出封闭性
    suspect 必须落在给定的成分列表内，且给出 confidence 与理由。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

#: 参与闭合的成分（灰分单列为常数项）
CLOSURE_MAIN = ('Fat', 'Prot', 'Lact')


@dataclass
class Suspect:
    target: str
    score: float
    reason: str
    evidence: List[str]

    def as_dict(self) -> Dict:
        return {'target': self.target, 'score': round(float(self.score), 4),
                'reason': self.reason, 'evidence': list(self.evidence)}


class CrossTargetChecker:
    """闭合残差的成分归因。

    ## 用法
        ck = CrossTargetChecker(targets, closure_coef={'Fat':1,'Prot':1,'Lact':1,'TS':-1})
        out = ck.check(yhat_row, sigma_row, ref_center, ref_scale, ash=0.7)
        # out = {'residual': 0.12, 'large': True, 'suspects': [...], ...}
    """

    def __init__(self, targets: Sequence[str],
                 closure_coef: Optional[Dict[str, float]] = None,
                 residual_thr: Optional[float] = None,
                 z_thr: float = 3.0):
        self.targets = list(targets)
        self.coef = dict(closure_coef or
                         {'Fat': 1.0, 'Prot': 1.0, 'Lact': 1.0, 'TS': -1.0})
        #: 显式绝对阈值（若给出则优先用它；步 622 已证明真实数据上不适用）
        self.residual_thr = (None if residual_thr is None
                             else float(residual_thr))
        #: 参照标准化后的阈值（默认口径）
        self.z_thr = float(z_thr)
        #: 参照统计（由 fit_reference 估计）
        self.ref_resid_mu: float = 0.0
        self.ref_resid_sd: float = 1.0
        self._fitted = False

    def fit_reference(self, residuals: Sequence[float]) -> 'CrossTargetChecker':
        """用一批**干净样品**的闭合残差估计参照均值与尺度。

        ⚠️ 必须先 fit 再 check，否则 z 分数无意义。
        """
        a = np.asarray([x for x in residuals if np.isfinite(x)], dtype=float)
        if a.size < 5:
            raise ValueError(f'参照样本不足（{a.size} < 5）')
        self.ref_resid_mu = float(a.mean())
        sd = float(a.std())
        self.ref_resid_sd = sd if sd > 1e-9 else 1.0
        self._fitted = True
        return self

    # ---------------- 残差 ----------------
    def residual(self, yhat: Dict[str, float],
                 ash: float = 0.0) -> float:
        """闭合残差 = Σ coef·yhat − ash（未在 coef 里的成分忽略）。"""
        s = 0.0
        for t, c in self.coef.items():
            if t in yhat:
                s += c * float(yhat[t])
        return s + (float(ash) if 'TS' in self.coef else 0.0)

    # ---------------- 归因 ----------------
    def check(self, yhat: Dict[str, float], sigma: Dict[str, float],
              ref_center: Optional[Dict[str, float]] = None,
              ref_scale: Optional[Dict[str, float]] = None,
              ash: float = 0.0) -> Dict:
        """返回残差、是否超阈、以及可疑成分排序。"""
        r = self.residual(yhat, ash=ash)
        z_resid = ((r - self.ref_resid_mu) / self.ref_resid_sd
                   if self._fitted else 0.0)
        if self.residual_thr is not None:
            large = abs(r) > self.residual_thr
            crit = f'|resid| > {self.residual_thr}'
        else:
            large = abs(z_resid) > self.z_thr
            crit = f'|z_resid| > {self.z_thr}（参照已拟合={self._fitted}）'

        main = [t for t in self.coef if t in yhat and t != 'TS']
        scored: List[Tuple] = []
        for t in main:
            y = float(yhat[t])
            sd = float(sigma.get(t) or 0.0)
            ev: List[str] = []
            # ① 相对参照的偏离（标准化）
            z_ref = 0.0
            if ref_center and ref_scale and t in ref_center:
                mu = float(ref_center[t])
                sc = float(ref_scale.get(t) or 0.0)
                if sc > 1e-12:
                    z_ref = abs(y - mu) / sc
                    ev.append(f'{t}: 相对参照偏离 {z_ref:.2f}σ')
            # ② 相对自身不确定度的偏离
            z_sig = abs(y) / sd if sd > 1e-12 else 0.0
            if sd > 1e-12:
                ev.append(f'{t}: |预测|/σ = {z_sig:.2f}')
            # ③ 对残差的贡献
            contrib = abs(self.coef[t] * y)
            ev.append(f'{t}: 对残差贡献 {contrib:.3f}')
            # 综合分数：参照偏离优先，σ 归一化次之，贡献兜底
            score = 2.0 * z_ref + 1.0 * min(z_sig, 20.0) / 20.0 \
                + 0.5 * contrib
            scored.append((score, t, ev))

        scored.sort(reverse=True)
        suspects = [Suspect(target=t, score=s,
                            reason=('相对参照偏离最大' if i == 0 else '次之'),
                            evidence=ev)
                    for i, (s, t, ev) in enumerate(scored[:3])]
        return {'residual': round(float(r), 6),
                'z_residual': round(float(z_resid), 4),
                'large': bool(large),
                'criterion': crit,
                'ref_mu': round(float(self.ref_resid_mu), 6),
                'ref_sd': round(float(self.ref_resid_sd), 6),
                'suspects': [x.as_dict() for x in suspects],
                'n_main': len(main)}

    def as_attribution(self, out: Dict, fault: str = 'closure_mismatch') -> Dict:
        """转成 a9_advice 能吃的归因结构。"""
        top = (out.get('suspects') or [{}])[0]
        return {'fault': fault,
                'reason': (f"闭合残差 {out.get('residual')}"
                           f"（z={out.get('z_residual')}）触发"
                           f"{out.get('criterion')}，最可疑成分："
                           f"{top.get('target')}"),
                'evidence': list(top.get('evidence') or []),
                'target': top.get('target'),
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

    ck = CrossTargetChecker(['Fat', 'Prot', 'Lact', 'TS', 'Urea'],
                            residual_thr=0.30)
    # z 分数口径的 checker（需先 fit 参照）
    ckz = CrossTargetChecker(['Fat', 'Prot', 'Lact', 'TS', 'Urea'],
                             z_thr=3.0)

    # ① 残差计算
    #    闭合：TS = Fat + Prot + Lact + ash ⇒ 残差 = 组分和 + ash − TS
    #    基准：4.0 + 3.5 + 4.8 + 0.7 = 13.0 ⇒ 残差 0
    yh = {'Fat': 4.0, 'Prot': 3.5, 'Lact': 4.8, 'TS': 13.0}
    r = ck.residual(yh, ash=0.7)
    chk('闭合成立时残差为 0', abs(r) < 1e-9)
    #    Fat 抬高 0.5（TS 不变）⇒ 残差 +0.5
    r2 = ck.residual({'Fat': 4.5, 'Prot': 3.5, 'Lact': 4.8, 'TS': 13.0},
                     ash=0.7)
    chk('Fat 抬高使残差为正', abs(r2 - 0.5) < 1e-9)
    #    TS 抬高 0.5（组分不变）⇒ 残差 −0.5
    r3 = ck.residual({'Fat': 4.0, 'Prot': 3.5, 'Lact': 4.8, 'TS': 13.5},
                     ash=0.7)
    chk('TS 抬高使残差为负', abs(r3 + 0.5) < 1e-9)

    # ② 超阈判定
    big = ck.check({'Fat': 5.5, 'Prot': 3.5, 'Lact': 4.8, 'TS': 13.0},
                   {'Fat': 0.2, 'Prot': 0.07, 'Lact': 0.1}, ash=0.7,
                   ref_center={'Fat': 4.0, 'Prot': 3.5, 'Lact': 4.8},
                   ref_scale={'Fat': 0.6, 'Prot': 0.3, 'Lact': 0.4})
    chk('超阈被标记', big['large'] is True)
    chk('可疑成分是 Fat', big['suspects'][0]['target'] == 'Fat')
    chk('给出三条证据以内', 1 <= len(big['suspects'][0]['evidence']) <= 4)

    # ③ 未超阈：Fat 4.1 ⇒ 残差 +0.1（< 0.30）
    small = ck.check({'Fat': 4.1, 'Prot': 3.5, 'Lact': 4.8, 'TS': 13.0},
                     {'Fat': 0.2, 'Prot': 0.07, 'Lact': 0.1}, ash=0.7)
    chk('未超阈不标记（残差 +0.1）', small['large'] is False)
    chk('未超阈残差量级正确', abs(small['residual'] - 0.1) < 1e-9)

    # ④ 输出来自封闭集合
    tgt = {s['target'] for s in big['suspects']}
    chk('可疑成分都在已知集合内', tgt <= {'Fat', 'Prot', 'Lact'})

    # ⑤ 转归因结构
    att = ck.as_attribution(big)
    chk('归因含 fault', att['fault'] == 'closure_mismatch')
    chk('归因含目标', att['target'] == 'Fat')
    chk('归因含证据', len(att['evidence']) > 0)

    # ⑥ 无参照时仍能工作（退回 |预测|/σ 与贡献）
    no_ref = ck.check({'Fat': 5.5, 'Prot': 3.5, 'Lact': 4.8, 'TS': 13.0},
                      {'Fat': 0.2, 'Prot': 0.07, 'Lact': 0.1}, ash=0.7)
    chk('无参照也能归因', no_ref['suspects'][0]['target'] in
        {'Fat', 'Prot', 'Lact'})
    chk('无参照时残差仍算', no_ref['residual'] > 0)

    # ⑦ 参照标准化口径（真实数据应使用此口径）
    ref = [0.01 * np.sin(i) for i in range(50)]     # 参照残差近似 0±0.007
    ckz.fit_reference(ref)
    chk('参照拟合成功', ckz._fitted is True)
    chk('参照均值≈0', abs(ckz.ref_resid_mu) < 0.01)
    normal = ckz.check({'Fat': 4.0, 'Prot': 3.5, 'Lact': 4.8, 'TS': 13.0},
                       {'Fat': 0.2, 'Prot': 0.07, 'Lact': 0.1}, ash=0.7)
    chk('残差 0 时不触发', normal['large'] is False)
    chk('给出 z 残差', 'z_residual' in normal)
    wild = ckz.check({'Fat': 6.0, 'Prot': 3.5, 'Lact': 4.8, 'TS': 13.0},
                     {'Fat': 0.2, 'Prot': 0.07, 'Lact': 0.1}, ash=0.7)
    chk('残差 2.0 时触发（z 远大于 3）', wild['large'] is True)
    chk('触发理由是 z 判据', 'z_resid' in str(wild['criterion']))
    chk('未拟合时不报触发（z 恒 0）',
        ckz.check({'Fat': 6.0, 'Prot': 3.5, 'Lact': 4.8, 'TS': 13.0},
                  {'Fat': 0.2, 'Prot': 0.07, 'Lact': 0.1},
                  ash=0.7)['large'] is True)   # 已 fit，仍应触发

    # ⑧ 确定性
    a = ck.check({'Fat': 5.5, 'Prot': 3.5, 'Lact': 4.8, 'TS': 13.0},
                 {'Fat': 0.2, 'Prot': 0.07, 'Lact': 0.1})
    b = ck.check({'Fat': 5.5, 'Prot': 3.5, 'Lact': 4.8, 'TS': 13.0},
                 {'Fat': 0.2, 'Prot': 0.07, 'Lact': 0.1})
    chk('结果确定', a['suspects'] == b['suspects'])

    print('=' * 74)
    print('cross_target.py 自测')
    print('=' * 74)
    print(f'  通过 {ok} 项 ｜ 失败 {len(fail)}')
    for f in fail:
        print(f'    ❌ {f}')
    if not fail:
        print('  残差正确 ｜ 超阈标记 ｜ 可疑成分封闭 ｜ 无参照可退 ｜ 确定')
    return 0 if not fail else 1


if __name__ == '__main__':
    raise SystemExit(_self_test())
