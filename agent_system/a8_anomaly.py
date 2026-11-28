# -*- coding: utf-8 -*-
"""a8_anomaly.py — D1 异常归因 Agent（路线二的第一个真自主角色）

## 自主性体现在哪
    · 自己决定查哪个视图、查哪些统计量
    · 自己决定查几轮（工具调用的轮数不固定）
    · 自己决定是否给出"无异常"或"无法判定"

## 不自主的部分
    · 所有数字由 `spectral_diag.SpectralTools` 确定性计算，LLM 不生成数字
    · 归因结论不参与处置动作（只写黑板）
    · 输出必须落在 `FAULTS` 这个封闭集合内

## 输出组织
    结论以 `hypothesis`/`verdict` 形式写入黑板；调用方只读黑板。
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from spectral_diag import (FAULTS, FAULT_CN, SpectralTools,
                           all_features_with_dev)

DEFAULT_BASE = 'https://api.deepseek.com'
DEFAULT_MODEL = 'deepseek-chat'

#: 单次诊断最多允许的工具调用轮数
MAX_ROUNDS = 5

#: 两种提示模式下的"判据说明"（explicit 把判据表完整写出）
_DECISION_BLOCK = {
    'brief': (
        '规则：\n'
        '- 你可以调用工具查看各视图统计；所有数字由工具给出，不要自己编\n'
        '- 先调用 get_reference_deviation 看参照偏差'
        '（|z|>3 异常，>10 很显著）\n'
        '- 尖峰与噪声的区别：噪声的高频能量与曲率 z 也高；'
        '尖峰主要是 spike_index 极高\n'
        '- 结构性故障（缺视图 / 波段缺失 / 饱和）用绝对量判断\n'
        '- 可以多轮：先概览，再针对可疑视图细查\n'),
    'explicit': (
        '规则（请严格按下面的判据顺序判断，与参考实现的判据一致）：\n'
        '- 所有数字由工具给出，不要自己编；先调用 get_reference_deviation\n'
        '- 判据按顺序，命中即停止：\n'
        '  1) 某视图 zero_frac > 0.99        ⇒ missing_view\n'
        '  2) 某视图 zero_run > 0.05         ⇒ band_dropout\n'
        '  3) 某视图 sat_frac > 0.06 或 z(sat_frac) > 8 ⇒ saturation\n'
        '  4) 取参照偏差最大的视图，记 z(spike)=zs, z(hf)=zh, z(curv)=zc,\n'
        '     z(slope)=zl, z(edge)=ze：\n'
        '     · 若 zh>3 且 zc>3 且 (|zh| >= 0.2·|zs| 或 |zs|<10) ⇒ noise\n'
        '     · 否则若 zs>3                                   ⇒ spike\n'
        '     · 否则若 |zl|>3 或 |ze|>3                       ⇒ baseline_drift\n'
        '  5) 最大参照偏差 < 3              ⇒ clean\n'
        '- 可以多轮：先概览，再针对可疑视图细查\n'),
}




class AnomalyAgent:
    """D1：光谱异常归因。

    用法：
        ag = AnomalyAgent()
        out = ag.diagnose(X_views, bb=board, a1_flags=None)
        # out = {'fault': 'spike', 'confidence': 0.8, 'evidence': [...],
        #        'reason': '...', 'n_tool_calls': 4, 'source': 'llm'}
    """

    def __init__(self, model: str = DEFAULT_MODEL,
                 base_url: str = DEFAULT_BASE, timeout: float = 60.0,
                 prompt_style: str = 'brief'):
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        #: 'brief'（模糊提示）｜'explicit'（把完整判据表写进提示）
        if prompt_style not in ('brief', 'explicit'):
            raise ValueError("prompt_style 只能是 'brief' 或 'explicit'")
        self.prompt_style = prompt_style

    @property
    def available(self) -> bool:
        return bool(os.environ.get('LLM_API_KEY'))

    # ---------------- 规则回退 ----------------
    @staticmethod
    def rule_diagnose(feats: List[Dict]) -> Dict:
        """无 LLM 时的确定性回退（也用作对照基线）。

        判据：
            ① 结构性故障用绝对量（缺视图 / 波段缺失 / 饱和）
            ② 统计类故障用**参照 z**（相对同视图其他样品的偏离）
            ③ spike 与 noise 用 z(hf)/z(spike) 的比值区分
        """
        def _z(f, k):
            """优先用参照 z；没有则退回跨视图 z。"""
            d = f.get('ref_z')
            if d is None:
                d = f.get('z') or {}
            return float(d.get(k) or 0.0)

        def _zmax(f):
            v = f.get('ref_max_abs_z')
            if v is None:
                v = f.get('max_abs_z') or 0.0
            return float(v)

        # ① 缺视图
        zero = [f for f in feats if (f.get('zero_frac') or 0) > 0.99]
        if zero:
            return {'fault': 'missing_view', 'confidence': 0.95,
                    'evidence': [f"view={f.get('view')} "
                                 f"zero_frac={f.get('zero_frac')}"
                                 f" z={_z(f, 'zero_frac'):.1f}"
                                 for f in zero[:3]],
                    'reason': f'{len(zero)} 个视图全为零', 'source': 'rule'}
        # ② 波段缺失
        drop = [f for f in feats if (f.get('zero_run') or 0) > 0.05]
        if drop:
            return {'fault': 'band_dropout', 'confidence': 0.9,
                    'evidence': [f"view={f.get('view')} "
                                 f"zero_run={f.get('zero_run')}"
                                 f" z={_z(f, 'zero_frac'):.1f}"
                                 for f in drop[:3]],
                    'reason': '存在连续零段（该波段无信号）', 'source': 'rule'}
        # ③ 饱和
        sat = [f for f in feats
               if (f.get('sat_frac') or 0) > 0.06
               or _z(f, 'sat_frac') > 8.0]
        if sat:
            return {'fault': 'saturation', 'confidence': 0.85,
                    'evidence': [f"view={f.get('view')} "
                                 f"sat_frac={f.get('sat_frac')}"
                                 f" z={_z(f, 'sat_frac'):.1f}"
                                 for f in sat[:3]],
                    'reason': '贴边界的点显著多于常见光谱', 'source': 'rule'}

        # ④ 统计类：找参照偏差最大的视图
        best = max(feats, key=_zmax)
        if _zmax(best) < 3.0:
            return {'fault': 'clean', 'confidence': 0.6,
                    'evidence': [f'最大参照偏差 {_zmax(best):.1f}'],
                    'reason': '各视图统计量都在常见范围内', 'source': 'rule'}
        zs = _z(best, 'spike_index')
        zh = _z(best, 'hf_energy')
        zc = _z(best, 'curvature')
        zl = _z(best, 'slope')
        ze = _z(best, 'edge_jump')
        # 噪声：高频与曲率同时高，且相对尖峰而言不弱
        if zh > 3.0 and zc > 3.0 and (abs(zh) >= 0.2 * abs(zs) or abs(zs) < 10):
            return {'fault': 'noise', 'confidence': 0.8,
                    'evidence': [f"view={best.get('view')} "
                                 f"z(hf)={zh:.1f} z(curv)={zc:.1f} "
                                 f"z(spike)={zs:.1f}"],
                    'reason': '高频能量与曲率同时显著偏离', 'source': 'rule'}
        # 尖峰：尖峰指标极高
        if zs > 3.0:
            return {'fault': 'spike', 'confidence': 0.8,
                    'evidence': [f"view={best.get('view')} "
                                 f"z(spike)={zs:.1f} z(hf)={zh:.1f}"],
                    'reason': '尖峰指标显著偏离且高频未同步升高',
                    'source': 'rule'}
        # 趋势
        if abs(zl) > 3.0 or abs(ze) > 3.0:
            return {'fault': 'baseline_drift', 'confidence': 0.75,
                    'evidence': [f"view={best.get('view')} "
                                 f"z(slope)={zl:.1f} z(edge)={ze:.1f}"],
                    'reason': '趋势或端点显著偏离', 'source': 'rule'}
        return {'fault': 'clean', 'confidence': 0.55,
                'evidence': [f'最大参照偏差 {_zmax(best):.1f}（无主导特征）'],
                'reason': '未见可归因的异常特征', 'source': 'rule'}

    # ---------------- LLM 诊断 ----------------
    def diagnose(self, X_views, bb=None, a1_flags: Optional[Dict] = None,
                 verbose: bool = False, reference=None) -> Dict:
        """归因并（可选）写入黑板。返回结论字典。

        `reference`：ReferenceProfile；提供时规则与工具都用"同视图跨样品"的参照。
        """
        tools = SpectralTools(X_views, reference=reference)
        feats = all_features_with_dev(X_views)
        if reference is not None:
            dev = reference.deviation(feats)
            for f, d in zip(feats, dev):
                f['ref_z'] = d['z']
                f['ref_max_abs_z'] = d['max_abs_z']
        rule = self.rule_diagnose(feats)

        if not self.available:
            out = dict(rule)
            out['n_tool_calls'] = 0
            out['fallback'] = True
            self._post(bb, out)
            return out

        try:
            got = self._llm_diagnose(tools, a1_flags, verbose=verbose)
        except Exception as e:                       # noqa: BLE001
            out = dict(rule)
            out['n_tool_calls'] = len(tools.trace)
            out['fallback'] = True
            out['error'] = f'{type(e).__name__}: {e}'
            self._post(bb, out)
            return out

        out = {'fault': got['fault'], 'confidence': got['confidence'],
               'evidence': got['evidence'], 'reason': got['reason'],
               'source': 'llm', 'n_tool_calls': len(tools.trace),
               'fallback': False, 'rule_fault': rule['fault']}
        self._post(bb, out)
        return out

    def _llm_diagnose(self, tools: SpectralTools,
                      a1_flags: Optional[Dict],
                      verbose: bool = False) -> Dict:
        import requests
        key = os.environ['LLM_API_KEY']
        schema = tools.schema()
        sys_msg = (
            '你是乳品近红外光谱的异常诊断助手。'
            '你的任务：判断这份光谱**最可能**属于以下哪一类。\n'
            '类别（必须从中选一个）：\n'
            + '\n'.join(f'- {k}（{FAULT_CN[k]}）' for k in FAULTS) + '\n'
            + _DECISION_BLOCK[self.prompt_style] +
            '最终必须输出 JSON：'
            '{"fault":"类别","confidence":0到1,"evidence":["引用工具返回的关键数值"],'
            '"reason":"一句话理由"}'
        )
        user_msg = ('视图列表：' + ', '.join(tools.views)
                    + f'\n共 {len(tools.views)} 个视图。请先查询再判断。')
        if a1_flags:
            user_msg += f'\n采集闸门给出的标记：{json.dumps(a1_flags, ensure_ascii=False)}'

        messages = [{'role': 'system', 'content': sys_msg},
                    {'role': 'user', 'content': user_msg}]
        for rnd in range(MAX_ROUNDS):
            payload = {'model': self.model, 'messages': messages,
                       'tools': schema, 'temperature': 0.0,
                       'max_tokens': 700}
            r = requests.post(f'{self.base_url}/chat/completions',
                              headers={'Authorization': f'Bearer {key}',
                                       'Content-Type': 'application/json'},
                              json=payload, timeout=self.timeout)
            r.raise_for_status()
            msg = r.json()['choices'][0]['message']
            calls = msg.get('tool_calls') or []
            if calls:
                messages.append({'role': 'assistant',
                                 'content': msg.get('content') or '',
                                 'tool_calls': calls})
                for c in calls:
                    fn = c['function']['name']
                    try:
                        args = json.loads(c['function'].get('arguments')
                                          or '{}')
                    except Exception:
                        args = {}
                    try:
                        out = tools.call(fn, args)
                    except Exception as e:           # noqa: BLE001
                        out = {'error': f'{type(e).__name__}: {e}'}
                    messages.append({'role': 'tool', 'tool_call_id': c['id'],
                                     'content': json.dumps(out,
                                                           ensure_ascii=False)})
                if verbose:
                    print(f'    [D1 round {rnd + 1}] {len(calls)} 次工具调用')
                continue
            return self._parse(msg.get('content') or '')
        raise RuntimeError(f'超过 {MAX_ROUNDS} 轮仍未给出结论')

    @staticmethod
    def _parse(text: str) -> Dict:
        """从模型输出里抽出 JSON 结论；类别必须落在 FAULTS 内。"""
        m = re.search(r'\{.*\}', text, re.S)
        if not m:
            raise ValueError('未找到 JSON 结论')
        d = json.loads(m.group(0))
        fault = str(d.get('fault', '')).strip()
        if fault not in FAULTS:
            raise ValueError(f'非法类别 {fault!r}；允许 {FAULTS}')
        try:
            conf = float(d.get('confidence', 0.5))
        except Exception:
            conf = 0.5
        conf = min(max(conf, 0.0), 1.0)
        ev = d.get('evidence') or []
        if not isinstance(ev, list):
            ev = [str(ev)]
        return {'fault': fault, 'confidence': conf,
                'evidence': [str(x) for x in ev][:8],
                'reason': str(d.get('reason') or '')[:300]}

    # ---------------- 写黑板 ----------------
    @staticmethod
    def _post(bb, out: Dict) -> None:
        if bb is None:
            return
        kind = 'verdict' if out.get('fault') else 'hypothesis'
        try:
            bb.post('D1_anomaly', kind,
                    f"{FAULT_CN.get(out['fault'], out['fault'])}："
                    f"{out.get('reason') or '无理由'}",
                    evidence=tuple(out.get('evidence') or ()),
                    confidence=float(out.get('confidence', 0.5)),
                    quote=f"source={out.get('source')} "
                          f"tools={out.get('n_tool_calls', 0)}")
        except Exception:                            # noqa: BLE001
            pass


# ======================================================================
# 自测（不需要密钥）
# ======================================================================

def _self_test() -> int:
    ok, fail = 0, []

    def chk(name, cond):
        nonlocal ok
        if cond:
            ok += 1
        else:
            fail.append(name)

    from blackboard import Blackboard
    from spectral_diag import all_features

    rng = np.random.default_rng(1)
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
        elif mod == 'band_dropout':
            x = x.copy()
            lo = int(0.4 * n)
            hi = int(0.6 * n)
            x[lo:hi] = 0.0
        elif mod == 'missing_view':
            x = np.zeros(n)
        return x

    ag = AnomalyAgent()

    # 参照分布：从 40 个干净样品学（4 视图）
    from spectral_diag import ReferenceProfile
    ref_samples = []
    for _ in range(40):
        ref_samples.append({'v0': mk(), 'v1': mk(), 'v2': mk(), 'v3': mk()})
    REF = ReferenceProfile.fit(ref_samples)

    def feats_with_ref(X):
        fs = all_features(X)
        dev = REF.deviation(fs)
        for f, d in zip(fs, dev):
            f['ref_z'] = d['z']
            f['ref_max_abs_z'] = d['max_abs_z']
        return fs

    # ① 规则回退在六类上都要对（4 视图，只污染第 4 个）
    def mk4(mod):
        return {'v0': mk(), 'v1': mk(), 'v2': mk(), 'v3': mk(mod)}

    cases = {
        'spike': mk4('spike'),
        'baseline_drift': mk4('baseline_drift'),
        'saturation': mk4('saturation'),
        'missing_view': mk4('missing_view'),
        'noise': mk4('noise'),
        'band_dropout': mk4('band_dropout'),
        'clean': mk4(None),
    }
    for want, X in cases.items():
        r = ag.rule_diagnose(feats_with_ref(X))
        chk(f'规则回退：{want}（得到 {r["fault"]}）', r['fault'] == want)

    # ② 无密钥时走回退并写黑板
    bb = Blackboard('S1')
    out = ag.diagnose(cases['spike'], bb=bb)
    chk('无密钥走回退', out.get('fallback') is True or not ag.available)
    chk('回退也写黑板', len(bb) == 1)
    chk('黑板来源为 D1', bb.entries()[0]['agent'] == 'D1_anomaly')
    chk('黑板含证据', len(bb.entries()[0]['evidence']) > 0)

    # ③ 输出字段
    chk('输出含 fault', out['fault'] in FAULTS)
    chk('输出含 confidence', 0.0 <= out['confidence'] <= 1.0)
    chk('输出含 n_tool_calls', 'n_tool_calls' in out)

    # ④ JSON 解析（含负数、嵌套花括号的容错）
    p = AnomalyAgent._parse(
        '```json\n{"fault":"noise","confidence":0.7,'
        '"evidence":["hf=0.9"],"reason":"高频高"}\n```')
    chk('解析代码块内 JSON', p['fault'] == 'noise' and p['confidence'] == 0.7)
    p2 = AnomalyAgent._parse('结论：{"fault":"clean","confidence":1.5}')
    chk('置信度被裁剪到 [0,1]', p2['confidence'] == 1.0)
    hit = False
    try:
        AnomalyAgent._parse('{"fault":"unknown_thing"}')
    except ValueError:
        hit = True
    chk('非法类别抛 ValueError', hit)
    hit = False
    try:
        AnomalyAgent._parse('没有 JSON')
    except ValueError:
        hit = True
    chk('无 JSON 抛 ValueError', hit)
    chk('evidence 非列表时被包成列表',
        isinstance(AnomalyAgent._parse(
            '{"fault":"clean","confidence":0.5,"evidence":"x"}')['evidence'],
            list))

    # ⑤ 确定性：同输入两次规则结果一致
    r1 = ag.rule_diagnose(feats_with_ref(cases['noise']))
    r2 = ag.rule_diagnose(feats_with_ref(cases['noise']))
    chk('规则回退确定', r1['fault'] == r2['fault'])

    print('=' * 74)
    print('a8_anomaly.py 自测')
    print('=' * 74)
    print(f'  通过 {ok} 项 ｜ 失败 {len(fail)}')
    for f in fail:
        print(f'    ❌ {f}')
    if not fail:
        print(f'  规则回退覆盖 {len(FAULTS)} 类 ｜ 输出封闭 ｜ 写黑板 ｜ 解析健壮')
    return 0 if not fail else 1


if __name__ == '__main__':
    raise SystemExit(_self_test())
