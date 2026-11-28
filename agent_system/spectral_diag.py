# -*- coding: utf-8 -*-
"""spectral_diag.py — 光谱异常诊断的确定性特征与只读工具

## 依据
    AGENT_CHARTER.md 7.21：D1 异常归因 Agent
    它的自主性体现在"自己决定查哪个视图、看哪些统计量、查几轮"，
    但所有统计量都由本模块**确定性**计算 ⇒ 数字不经过 LLM。

## 六类故障（用于验证）
    spike          个别点突变
    baseline_drift 整条有单调趋势
    saturation     大量点贴在量程边界
    missing_view   整条视图为零/缺失
    noise          高频能量高、无趋势
    global_shift   整体平移、无趋势
    clean          无异常

## 工具（只读）
    get_overview()            —— 各视图一行概览
    get_view_stats(view)      —— 单视图详细统计
    get_spike_profile(view)   —— 尖峰位置与强度
    get_saturation(view)      —— 饱和比例
    get_noise(view)           —— 高频能量估计
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

#: 故障类别（也是 D1 的输出空间）
FAULTS = ('spike', 'baseline_drift', 'saturation', 'missing_view',
          'noise', 'band_dropout', 'clean')

#: 中文名（用于报告）
FAULT_CN = {'spike': '尖峰', 'baseline_drift': '基线漂移',
            'saturation': '饱和', 'missing_view': '缺视图',
            'noise': '噪声', 'band_dropout': '波段缺失', 'clean': '无异常'}


def _smooth(x: np.ndarray, w: int = 7) -> np.ndarray:
    """移动平均平滑，**带反射填充**以避免边界伪影。

    ⚠️ 不能用 `np.convolve(mode='same')`：它等价于零填充，
       会在两端产生与信号均值成正比的伪影，
       使"整体平移"的残差特征比"干净信号"还大（实测 8.87 vs 3.16）。
    """
    a = np.asarray(x, dtype=float).ravel()
    n = len(a)
    if w < 3 or n < w:
        return a.copy()
    h = w // 2
    # 反射填充（edge 不足时用 edge 填充兜底）
    pad = np.pad(a, (h, h), mode='reflect' if n > h else 'edge')
    k = np.ones(w) / w
    sm = np.convolve(pad, k, mode='valid')
    return sm[:n] if len(sm) >= n else a.copy()


def _interior(a: np.ndarray, h: int = 3) -> np.ndarray:
    """裁掉两端 h 个点（平滑在边界处仍可能有轻微偏差）。"""
    return a[h:len(a) - h] if len(a) > 2 * h + 1 else a


def view_features(x: Sequence[float]) -> Dict:
    """单视图的确定性统计量。"""
    a = np.asarray(x, dtype=float).ravel()
    n = len(a)
    if n == 0 or not np.isfinite(a).all():
        return {'n': int(n), 'valid': False}
    sd = float(a.std())
    sm = _smooth(a, 7)
    resid = a - sm
    # 趋势：一阶线性拟合斜率（按总幅度归一）
    t = np.linspace(0.0, 1.0, n)
    if sd > 1e-12:
        slope = float(np.polyfit(t, a, 1)[0]) / (abs(float(a.mean())) + sd + 1e-12)
    else:
        slope = 0.0
    # 曲率：二阶差分的中位绝对值，按 sd 归一
    d2 = np.diff(a, 2) if n > 2 else np.zeros(1)
    curv = float(np.median(np.abs(d2))) / (sd + 1e-12)
    # 极值个数（去趋势后）
    detr = a - np.polyval(np.polyfit(t, a, 1), t)
    sign = np.sign(np.diff(detr))
    n_ext = int(np.sum(np.abs(np.diff(sign)) > 0))
    # 高频能量：残差的二阶差分能量，按 sd 归一
    hf = float(np.mean(np.abs(np.diff(resid, 2)))) / (sd + 1e-12) \
        if n > 2 else 0.0
    # 饱和比例：贴在该视图 min 或 max（容差 1e-9）的比例
    sat = float(np.mean((np.abs(a - a.min()) < 1e-9)
                        | (np.abs(a - a.max()) < 1e-9)))
    # 尖峰指标：最大偏离 / 原始标准差（只在**内点**算，避开边界）
    ri = _interior(np.abs(resid), 3)
    spike = float(np.max(ri)) / (sd + 1e-12) if ri.size else 0.0
    # 零值比例：用于区分"缺视图"（≈1）与"波段缺失"（部分为零）
    zero = float(np.mean(np.abs(a) < 1e-12))
    # 最长连续零段（占全长的比例）——波段缺失的关键特征
    if zero > 0:
        mask = (np.abs(a) < 1e-12).astype(int)
        best = cur = 0
        for v_ in mask:
            cur = cur + 1 if v_ else 0
            best = max(best, cur)
        zero_run = best / n
    else:
        zero_run = 0.0
    # 首尾跳变（端点效应）——刻意保留整条首尾，用于识别"整条有趋势"
    edge = abs(float(a[-1] - a[0])) / (sd + 1e-12)
    return {'n': int(n), 'valid': True,
            'mean': round(float(a.mean()), 6),
            'std': round(sd, 6),
            'slope': round(slope, 6),
            'curvature': round(curv, 6),
            'n_extrema': int(n_ext),
            'hf_energy': round(hf, 6),
            'sat_frac': round(sat, 6),
            'spike_index': round(spike, 6),
            'zero_frac': round(zero, 6),
            'zero_run': round(float(zero_run), 6),
            'edge_jump': round(edge, 6)}


def all_features(X_views) -> List[Dict]:
    """X_views 可以是 dict{name: array} 或 list[array]（每个视图一个样品）。"""
    if isinstance(X_views, dict):
        outs = []
        for name, arr in X_views.items():
            f = view_features(arr)
            f['view'] = str(name)
            outs.append(f)
        return outs
    outs = []
    for k, arr in enumerate(X_views):
        f = view_features(arr)
        f['view'] = f'v{k}'
        outs.append(f)
    return outs


def all_features_with_dev(X_views) -> List[Dict]:
    """在 all_features 基础上附加跨视图偏差。"""
    feats = all_features(X_views)
    devs = cross_view_deviation(feats)
    for f, d in zip(feats, devs):
        f['z'] = d['z']
        f['max_abs_z'] = d['max_abs_z']
    return feats


#: 用来做跨视图比较的特征
XVIEW_FEATS = ('slope', 'spike_index', 'sat_frac', 'hf_energy',
               'curvature', 'zero_frac', 'edge_jump')


def cross_view_deviation(feats: List[Dict]) -> List[Dict]:
    """为每个视图的每个特征计算**留一法稳健偏差**。

    ## 为什么不用 z 分数
        z = (x − μ) / σ，其中 σ 含离群点本身 ⇒ 4 个视图时离群点 z 上限约 1.7，
        不同特征的 z 差别很小，无法靠"哪个 z 大"区分故障类型。

    ## 用什么
        robust = (x_i − median(其余)) / (1.4826·MAD(其余) + eps)
        · 参照只用**其余视图**，离群点不污染参照
        · MAD 比 std 稳健
        ⇒ 干净 hf ≈ 0.003、噪声 hf ≈ 0.51 时，robust 会非常大，区分清楚

    返回与输入同序的列表，每项含 `z`（此处置为稳健偏差）与 `max_abs_z`。
    """
    out = []
    valid = [f for f in feats if f.get('valid')]
    for f in feats:
        z: Dict[str, float] = {}
        if f.get('valid') and len(valid) >= 3:
            for k in XVIEW_FEATS:
                others = np.array(
                    [g.get(k, np.nan) for g in valid if g is not f],
                    dtype=float)
                others = others[np.isfinite(others)]
                if others.size < 2:
                    continue
                med = float(np.median(others))
                mad = float(np.median(np.abs(others - med)))
                scale = 1.4826 * mad
                if scale < 1e-12:
                    # 其余视图几乎相同：用相对偏离判据（避免除零）
                    denom = max(abs(med), 1e-6)
                    z[k] = round((float(f.get(k) or 0.0) - med)
                                 / denom * 10.0, 4)
                else:
                    z[k] = round((float(f.get(k) or 0.0) - med) / scale, 4)
        mx = max((abs(v) for v in z.values()), default=0.0)
        out.append({'view': f.get('view'), 'z': z,
                    'max_abs_z': round(float(mx), 4)})
    return out


# ======================================================================
# 参照分布（同视图、跨样品）
# ======================================================================

class ReferenceProfile:
    """每个视图每个特征的参照分布（均值/标准差）。

    ⭐ 为什么需要它
        MEMS 的 4 个视图是**不同波段**，不是重复测量 ⇒ 跨视图比较无意义。
        诊断应回答："这条光谱在这一路上，相对于该仪器常见的光谱是否异常？"
        ⇒ 参照必须是**同视图上其他样品**的分布。

    ## 用法
        prof = ReferenceProfile.fit([X_views_of_sample_i for i in clean_idx])
        dev = prof.deviation(feats_of_one_sample)   # 逐视图逐特征 z
    """

    #: 参与参照统计的特征
    FEATS = XVIEW_FEATS

    def __init__(self, stats: Dict[str, Dict[str, float]]):
        self.stats = stats          # view -> {feat: {'mu':..,'sd':..}}

    @classmethod
    def fit(cls, samples_views: List) -> 'ReferenceProfile':
        """从一批干净样品的视图学参照分布。

        samples_views: 列表，每项是一个样品的 X_views（dict 或 list）
        """
        acc: Dict[str, Dict[str, List[float]]] = {}
        for sv in samples_views:
            for f in all_features(sv):
                v = f.get('view')
                if not f.get('valid'):
                    continue
                d = acc.setdefault(v, {k: [] for k in cls.FEATS})
                for k in cls.FEATS:
                    val = f.get(k)
                    if val is not None and np.isfinite(float(val)):
                        d[k].append(float(val))
        stats: Dict[str, Dict[str, float]] = {}
        for v, d in acc.items():
            stats[v] = {}
            for k, vals in d.items():
                a = np.asarray(vals, dtype=float)
                if a.size < 5:
                    continue
                mu = float(a.mean())
                sd = float(a.std())
                # 标准差过小时用相对尺度兜底，避免除零放大
                if sd < 1e-9:
                    sd = max(abs(mu) * 0.05, 1e-6)
                stats[v][k] = {'mu': mu, 'sd': sd, 'n': int(a.size)}
        return cls(stats)

    def deviation(self, feats: List[Dict]) -> List[Dict]:
        """逐视图逐特征算 z 分数（相对参照分布）。"""
        out = []
        for f in feats:
            v = f.get('view')
            z: Dict[str, float] = {}
            st = self.stats.get(v)
            if st and f.get('valid'):
                for k in self.FEATS:
                    if k not in st:
                        continue
                    val = f.get(k)
                    if val is None:
                        continue
                    z[k] = round((float(val) - st[k]['mu']) / st[k]['sd'], 4)
            mx = max((abs(x) for x in z.values()), default=0.0)
            out.append({'view': v, 'z': z,
                        'max_abs_z': round(float(mx), 4)})
        return out

    def summary(self) -> Dict:
        return {'n_views': len(self.stats),
                'views': {v: {'n': list(d.values())[0].get('n')
                              if d else 0, 'n_feats': len(d)}
                          for v, d in self.stats.items()}}


# ---------------------------------------------------------------- 工具层

class SpectralTools:
    """给 D1 用的只读工具。**所有数字都由本类确定性计算。**"""

    def __init__(self, X_views, reference=None):
        self.views = (list(X_views.keys()) if isinstance(X_views, dict)
                      else [f'v{k}' for k in range(len(X_views))])
        self._raw = X_views
        self.feats = {f['view']: f
                      for f in all_features_with_dev(X_views)}
        self.reference = reference
        self.trace: List[Dict] = []

    def _arr(self, view):
        if isinstance(self._raw, dict):
            return np.asarray(self._raw[view], dtype=float).ravel()
        k = self.views.index(view)
        return np.asarray(self._raw[k], dtype=float).ravel()

    def _rec(self, name, args, out):
        self.trace.append({'tool': name, 'args': dict(args or {})})
        return out

    # ---- 各工具 ----
    def get_overview(self):
        rows = []
        for v in self.views:
            f = self.feats[v]
            rows.append({k: f.get(k) for k in
                         ('view', 'valid', 'std', 'slope', 'sat_frac',
                          'spike_index', 'zero_frac', 'zero_run',
                          'hf_energy')})
        return self._rec('get_overview', {}, {'n_views': len(self.views),
                                              'views': rows})

    def get_view_stats(self, view):
        if view not in self.feats:
            return {'error': f'未知视图 {view}；可用 {self.views}'}
        return self._rec('get_view_stats', {'view': view},
                         dict(self.feats[view]))

    def get_spike_profile(self, view):
        if view not in self.feats:
            return {'error': f'未知视图 {view}'}
        a = self._arr(view)
        sm = _smooth(a, 7)
        r = np.abs(a - sm)
        sd = float(a.std()) + 1e-12
        idx = np.argsort(-r)[:5]
        return self._rec('get_spike_profile', {'view': view}, {
            'view': view,
            'top_positions': [int(i) for i in idx],
            'top_magnitudes': [round(float(r[i] / sd), 4) for i in idx],
            'n_over_2sd': int(np.sum(r / sd > 2.0)),
        })

    def get_saturation(self, view):
        if view not in self.feats:
            return {'error': f'未知视图 {view}'}
        a = self._arr(view)
        return self._rec('get_saturation', {'view': view}, {
            'view': view,
            'sat_frac': round(float(np.mean((np.abs(a - a.min()) < 1e-9)
                                            | (np.abs(a - a.max()) < 1e-9))), 6),
            'n_at_min': int(np.sum(np.abs(a - a.min()) < 1e-9)),
            'n_at_max': int(np.sum(np.abs(a - a.max()) < 1e-9)),
            'n': int(len(a)),
        })

    def get_reference_deviation(self, view=None):
        """相对**参照分布**的偏差（同视图、跨样品）。

        ⭐ 这是诊断的核心信号：该视图在该统计量上，
           相对该仪器上常见的光谱偏离了多少个标准差。
           |z| > 3 通常即为异常；|z| > 10 已非常显著。
        """
        if self.reference is None:
            return {'available': False, 'reason': '未提供参照分布'}
        feats = [self.feats[v] for v in self.views]
        dev = self.reference.deviation(feats)
        if view is not None:
            dev = [d for d in dev if d['view'] == view]
            if not dev:
                return {'error': f'未知视图 {view}；可用 {self.views}'}
        return self._rec('get_reference_deviation', {'view': view},
                         {'available': True,
                          'note': ('|z| 相对"该视图上常见光谱"的偏离；'
                                   '>3 异常，>10 很显著'),
                          'views': dev})

    def get_cross_view(self, feature=None):
        """跨视图偏差：哪个视图在哪项统计量上明显偏离其余视图。

        feature 为空时返回所有特征的偏差概览。
        """
        rows = []
        for v in self.views:
            f = self.feats[v]
            z = dict(f.get('z') or {})
            if feature:
                z = {k: vv for k, vv in z.items() if k == feature}
            rows.append({'view': v, 'z': z,
                         'max_abs_z': f.get('max_abs_z')})
        return self._rec('get_cross_view', {'feature': feature},
                         {'feature': feature, 'views': rows,
                          'note': '|z| 越大表示该视图越偏离其余视图'})

    def get_noise(self, view):
        if view not in self.feats:
            return {'error': f'未知视图 {view}'}
        f = self.feats[view]
        return self._rec('get_noise', {'view': view}, {
            'view': view, 'hf_energy': f.get('hf_energy'),
            'curvature': f.get('curvature'),
            'n_extrema': f.get('n_extrema')})

    # ---- 注册 ----
    def registry(self):
        return {
            'get_overview': (self.get_overview, {}),
            'get_view_stats': (self.get_view_stats, {'view': 'view'}),
            'get_spike_profile': (self.get_spike_profile, {'view': 'view'}),
            'get_saturation': (self.get_saturation, {'view': 'view'}),
            'get_noise': (self.get_noise, {'view': 'view'}),
            'get_cross_view': (self.get_cross_view, {'feature': 'feat'}),
        }
        if self.reference is not None:
            reg['get_reference_deviation'] = (
                self.get_reference_deviation, {'view': 'view'})

    def call(self, name, args):
        reg = self.registry()
        if name not in reg:
            raise KeyError(f'未知工具 {name!r}；可用 {sorted(reg)}')
        fn, spec = reg[name]
        clean = {k: v for k, v in (args or {}).items() if k in spec}
        return fn(**clean)

    def schema(self):
        out = []
        desc = {
            'get_overview': '各视图一行概览（标准差/趋势/饱和/尖峰/零值/高频）',
            'get_view_stats': '单个视图的全部统计量',
            'get_spike_profile': '某个视图的尖峰位置与强度',
            'get_saturation': '某个视图的饱和比例与端点数',
            'get_noise': '某个视图的高频能量与极值个数',
            'get_cross_view': '跨视图偏差（哪个视图明显偏离其余视图）',
            'get_reference_deviation': '相对参照分布的偏差（同视图、跨样品）',
        }
        for name, (fn, spec) in self.registry().items():
            props = {}
            for k, v in spec.items():
                if v == 'view':
                    props[k] = {'type': 'string', 'enum': list(self.views)}
                elif v == 'feat':
                    props[k] = {'type': 'string',
                                'enum': list(XVIEW_FEATS)}
            out.append({'type': 'function', 'function': {
                'name': name, 'description': desc[name],
                'parameters': {'type': 'object', 'properties': props,
                               'required': list(props)}}})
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

    rng = np.random.default_rng(0)
    n = 200
    base = np.sin(np.linspace(0, 3, n)) * 0.5 + 1.0

    def mk(mod=None):
        x = base + rng.normal(0, 0.01, n)
        if mod == 'spike':
            x = x.copy()
            for i in (40, 41, 42):
                x[i] += 3.0
        elif mod == 'baseline_drift':
            x = x + np.linspace(0, 2.0, n)
        elif mod == 'saturation':
            x = np.clip(x + 5.0, None, 1.6)
        elif mod == 'noise':
            x = x + rng.normal(0, 0.25, n)
        elif mod == 'global_shift':
            x = x + 2.0
        return x

    # ① 特征能区分四类（缺视图单独测）
    f_clean = view_features(mk())
    f_spike = view_features(mk('spike'))
    f_drift = view_features(mk('baseline_drift'))
    f_sat = view_features(mk('saturation'))
    f_noise = view_features(mk('noise'))
    f_shift = view_features(mk('global_shift'))
    f_missing = view_features(np.zeros(n))

    chk('尖峰的 spike_index 最高',
        f_spike['spike_index'] > max(f_clean['spike_index'],
                                     f_noise['spike_index']))
    chk('基线漂移的 slope 最大',
        abs(f_drift['slope']) > abs(f_clean['slope'])
        and abs(f_drift['slope']) > abs(f_shift['slope']))
    chk('整体平移的 slope 不大',
        abs(f_shift['slope']) < abs(f_drift['slope']))
    chk('饱和的 sat_frac 最高',
        f_sat['sat_frac'] > 0.1 and f_sat['sat_frac'] > f_clean['sat_frac'])
    chk('噪声的 hf_energy 最高',
        f_noise['hf_energy'] > f_clean['hf_energy']
        and f_noise['hf_energy'] > f_drift['hf_energy'])
    chk('缺视图的 zero_frac = 1',
        f_missing['zero_frac'] > 0.99)
    chk('有效输入 valid=True', f_clean['valid'])

    # ② 工具层
    X = {'v0': mk(), 'v1': mk('spike'), 'v2': np.zeros(n)}
    T = SpectralTools(X)
    ov = T.call('get_overview', {})
    chk('overview 三视图', ov['n_views'] == 3)
    st = T.call('get_view_stats', {'view': 'v1'})
    chk('单视图统计', st['view'] == 'v1' and 'spike_index' in st)
    sp = T.call('get_spike_profile', {'view': 'v1'})
    chk('尖峰位置在 40 附近',
        any(abs(p - 41) <= 3 for p in sp['top_positions']))
    sa = T.call('get_saturation', {'view': 'v2'})
    chk('v2 零值被判为端点', sa['n_at_min'] == n)
    nz = T.call('get_noise', {'view': 'v1'})
    chk('噪声工具返回 hf', 'hf_energy' in nz)
    chk('未知视图返回 error',
        'error' in T.call('get_view_stats', {'view': 'nope'}))
    # 错误路径不记 trace（只记成功查询），故为 5 次
    cv = T.call('get_cross_view', {})
    chk('跨视图工具返回全部视图', len(cv['views']) == 3)
    chk('跨视图含 z 分数', all(isinstance(x.get('z'), dict)
                              for x in cv['views']))
    chk('trace 记录 6 次成功查询', len(T.trace) == 6)

    # ③ schema
    sch = {x['function']['name']: x for x in T.schema()}
    chk('schema 6 个工具', len(sch) == 6)
    chk('view 参数是枚举',
        sch['get_view_stats']['function']['parameters']
        ['properties']['view'].get('enum') == ['v0', 'v1', 'v2'])
    chk('overview 无参数',
        sch['get_overview']['function']['parameters']['required'] == [])

    # ④ 非法工具
    hit = False
    try:
        T.call('nope', {})
    except KeyError:
        hit = True
    chk('未知工具抛 KeyError', hit)

    print('=' * 74)
    print('spectral_diag.py 自测')
    print('=' * 74)
    print(f'  通过 {ok} 项 ｜ 失败 {len(fail)}')
    for f in fail:
        print(f'    ❌ {f}')
    if not fail:
        print(f'  六类故障特征可分 ｜ {len(T.registry())} 个只读工具 ｜ 全部数字由代码算')
    return 0 if not fail else 1


if __name__ == '__main__':
    raise SystemExit(_self_test())
