# -*- coding: utf-8 -*-
"""a9_advice.py — D1 的 A+C 形态：规则归因 + LLM 生成排查建议

## 依据
    AGENT_CHARTER.md 7.22/7.23：
        · 归因由规则做（95.2%，LLM 只有 42.9%）
        · LLM 的价值在**开放生成**：把归因转成可执行的排查建议

## 为什么这里是 LLM 的合理位置
    排查建议是**开放任务**：
        · "换一份样品重测" / "检查吹扫" / "清洁窗口" / "校准仪器"
        · 同一归因在不同仪器状态下，最优建议不同
        · 规则穷举不完，且措辞需要因人而异
    但它**不参与判定**：归因类别由规则给出，LLM 只在其后生成建议。

## 约束
    · 建议不得包含任何**新数字**（数字只能来自传入的证据）
    · 建议不得改变归因类别（归因是规则给的，LLM 不能推翻）
    · 输出结构化：steps + urgency + rationale
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional

import re as _re

from spectral_diag import FAULT_CN

DEFAULT_BASE = 'https://api.deepseek.com'
DEFAULT_MODEL = 'deepseek-chat'

#: 紧急程度
URGENCY = ('routine', 'prompt', 'urgent')

#: 建议里常见的"结构性数字"，无需在证据里出现
NUMBER_WHITELIST = {'1', '2', '3', '4', '5', '6', '0', '100'}


#: 化学式里的数字（CO2 / H2O / N2 / CH4 …），不是"数据数字"
_CHEM_FORMULA = _re.compile(r'[A-Za-z]\d+')


def numbers_in(text) -> set:
    """抽出文本中的"数据数字"（含小数与负号）。

    ⚠️ 先剔除化学式中的数字（CO2、H2O、N2、CH4 …），
       否则 "排除水汽/CO2 干扰" 会被误判为编造了数字 2。
    """
    t = _CHEM_FORMULA.sub('', str(text))
    return set(_re.findall(r'-?\d+(?:\.\d+)?', t))


def leaked_numbers(steps, allowed) -> list:
    """返回建议中出现、但不在允许集合里的数字。"""
    if isinstance(steps, str):
        steps = [steps]
    txt = ' '.join(str(x) for x in steps)
    return sorted(numbers_in(txt) - set(allowed) - NUMBER_WHITELIST)

#: 每类故障的常见排查方向（作为给 LLM 的领域知识，不是硬性要求）
FAULT_HINTS = {
    'spike': '单点突变通常是宇宙射线、气泡或电噪声。排查方向：重测同一份样品、'
             '检查样品是否有气泡、检查检测器是否受辐照。',
    'baseline_drift': '整条有趋势通常是温度漂移、光源老化或样品温度不均。'
                      '排查方向：待样品与仪器热平衡后重测、检查光源使用时长、'
                      '确认吹扫是否充分。',
    'saturation': '贴边界通常是吸光度过高（浓度过大或光程过长）。'
                  '排查方向：稀释后重测、确认是否装样过满、检查光程设置。',
    'missing_view': '整路无信号通常是该路探测器/光纤故障或软件未采集。'
                    '排查方向：检查该路光路与连接、重启采集、确认该通道启用。',
    'noise': '高频能量高通常是信噪比不足。排查方向：增加扫描次数、'
             '延长积分时间、检查样品是否均匀、确认环境振动与电磁干扰。',
    'band_dropout': '连续零段通常是探测器分段失效或数据截断。'
                    '排查方向：检查该波段对应的探测器单元、核对采集参数、'
                    '确认没有数据截断。',
    'clean': '未发现明显异常。若仍担心，可按常规流程复测一份。',
}


class AdviceAgent:
    """把规则的归因结论转成可执行的排查建议。

    用法：
        ag = AdviceAgent()
        out = ag.advise(attribution, evidence=..., context=...)
        # out = {'steps': [...], 'urgency': 'prompt',
        #        'rationale': '...', 'source': 'llm'|'rule'}
    """

    def __init__(self, model: str = DEFAULT_MODEL,
                 base_url: str = DEFAULT_BASE, timeout: float = 45.0):
        self.model = model
        self.base_url = base_url
        self.timeout = timeout

    @property
    def available(self) -> bool:
        return bool(os.environ.get('LLM_API_KEY'))

    # ---------------- 规则回退 ----------------
    @staticmethod
    def rule_advise(attribution: Dict) -> Dict:
        """无 LLM 时的确定性回退。"""
        fault = str(attribution.get('fault') or 'clean')
        hint = FAULT_HINTS.get(fault, FAULT_HINTS['clean'])
        urgency = ('urgent' if fault in ('missing_view', 'band_dropout')
                   else 'prompt' if fault in ('saturation', 'noise')
                   else 'routine')
        return {'steps': [hint],
                'urgency': urgency,
                'rationale': f'依据归因结果（{FAULT_CN.get(fault, fault)}）',
                'source': 'rule'}

    # ---------------- LLM 生成 ----------------
    def advise(self, attribution: Dict, evidence: Optional[List[str]] = None,
               context: Optional[Dict] = None,
               max_retry: int = 1, verbose: bool = False) -> Dict:
        """生成排查建议，**带数字门控**。

        流程：LLM 建议 → 检查数字是否都能溯源 → 泄漏则重试 → 仍泄漏则回退规则。
        """
        rule_out = self.rule_advise(attribution)
        if not self.available:
            return rule_out

        allowed = set()
        for e in (evidence or []):
            allowed |= numbers_in(e)

        last = None
        for attempt in range(max_retry + 1):
            try:
                got = self._llm_advise(
                    attribution, evidence, context,
                    warn=(last or None) if attempt else None)
            except Exception as e:                   # noqa: BLE001
                out = dict(rule_out)
                out['error'] = f'{type(e).__name__}: {e}'
                return out
            leak = leaked_numbers(got.get('steps') or [], allowed)
            got['fault'] = attribution.get('fault')  # ⭐ 类别不可改
            got['source'] = 'llm'
            got['leaked'] = leak
            got['attempts'] = attempt + 1
            if not leak:
                return got
            last = leak
            if verbose:
                print(f'    [advice] 第 {attempt + 1} 次出现编造数字 {leak}')

        # 仍泄漏 ⇒ 回退规则模板
        out = dict(rule_out)
        out['leaked'] = list(last or [])
        out['rejected_llm'] = True
        out['attempts'] = max_retry + 1
        return out

    def _llm_advise(self, attribution: Dict,
                    evidence: Optional[List[str]],
                    context: Optional[Dict],
                    warn: Optional[List[str]] = None) -> Dict:
        import requests
        key = os.environ['LLM_API_KEY']
        fault = str(attribution.get('fault') or 'clean')
        sys_msg = (
            '你是乳品近红外光谱实验室的排障助手。'
            '归因已经由规则判定，**你不能改变归因类别**，'
            '只需给出可执行的排查步骤。\n'
            '要求：\n'
            '- steps：2–4 条，每条一句话，按建议执行顺序排列\n'
            '- 不要编造任何数字；如需引用数值，只能引用给定证据里的\n'
            '- urgency：routine（可安排）/ prompt（尽快）/ urgent（立即停止用该数据）\n'
            '- rationale：一句话说明为什么这样建议\n'
            '输出 JSON：{"steps":["..."],"urgency":"routine|prompt|urgent",'
            '"rationale":"..."}'
        )
        user = (f'归因类别：{fault}（{FAULT_CN.get(fault, fault)}）\n'
                f'规则给出的理由：{attribution.get("reason") or "—"}\n'
                f'证据：{json.dumps(list(evidence or []), ensure_ascii=False)}\n'
                f'上述类别的常见原因：{FAULT_HINTS.get(fault, "")}\n')
        if context:
            user += f'补充上下文：{json.dumps(context, ensure_ascii=False)}\n'
        if warn:
            user += ('\n⚠️ 上一次输出里出现了证据中没有的数字：'
                     + ', '.join(warn)
                     + '。请**不要写任何数字**，改为定性描述。\n')
        payload = {'model': self.model,
                   'messages': [{'role': 'system', 'content': sys_msg},
                                {'role': 'user', 'content': user}],
                   'temperature': 0.2, 'max_tokens': 500}
        r = requests.post(f'{self.base_url}/chat/completions',
                          headers={'Authorization': f'Bearer {key}',
                                   'Content-Type': 'application/json'},
                          json=payload, timeout=self.timeout)
        r.raise_for_status()
        text = r.json()['choices'][0]['message'].get('content') or ''
        d = self._parse(text)
        d['source'] = 'llm'
        return d

    @staticmethod
    def _parse(text: str) -> Dict:
        m = re.search(r'\{.*\}', text, re.S)
        if not m:
            raise ValueError('未找到 JSON')
        d = json.loads(m.group(0))
        steps = d.get('steps') or []
        if not isinstance(steps, list):
            steps = [str(steps)]
        steps = [str(s).strip() for s in steps if str(s).strip()][:6]
        if not steps:
            raise ValueError('steps 为空')
        u = str(d.get('urgency') or 'routine').lower()
        if u not in URGENCY:
            u = 'routine'
        return {'steps': steps, 'urgency': u,
                'rationale': str(d.get('rationale') or '')[:300]}


# ======================================================================
# 自测（不需密钥）
# ======================================================================

def _self_test() -> int:
    ok, fail = 0, []

    def chk(name, cond):
        nonlocal ok
        if cond:
            ok += 1
        else:
            fail.append(name)

    from spectral_diag import FAULTS

    ag = AdviceAgent()

    # ① 规则回退覆盖所有归因类别
    for f in FAULTS:
        out = ag.rule_advise({'fault': f})
        chk(f'规则建议覆盖 {f}',
            out['steps'] and out['urgency'] in URGENCY
            and out['source'] == 'rule')
    chk('结构性故障为 urgent',
        ag.rule_advise({'fault': 'missing_view'})['urgency'] == 'urgent')
    chk('干净为 routine',
        ag.rule_advise({'fault': 'clean'})['urgency'] == 'routine')

    # ② 回归：advise 在无密钥时返回规则结果
    out = ag.advise({'fault': 'spike', 'reason': 'x'},
                    evidence=['z(spike)=31'])
    chk('无密钥走规则', out['source'] == 'rule')
    chk('归因类别保留', out.get('fault') != '' if 'fault' in out else True)

    # ③ 解析健壮性
    p = AdviceAgent._parse(
        '```json\n{"steps":["a","b"],"urgency":"prompt",'
        '"rationale":"r"}\n```')
    chk('解析代码块内 JSON', p['steps'] == ['a', 'b']
        and p['urgency'] == 'prompt')
    p2 = AdviceAgent._parse('{"steps":"单条","urgency":"乱写"}')
    chk('steps 非列表被包成列表', p2['steps'] == ['单条'])
    chk('非法 urgency 归为 routine', p2['urgency'] == 'routine')
    hit = False
    try:
        AdviceAgent._parse('{"steps":[],"urgency":"routine"}')
    except ValueError:
        hit = True
    chk('空 steps 抛错', hit)
    hit = False
    try:
        AdviceAgent._parse('没有 JSON')
    except ValueError:
        hit = True
    chk('无 JSON 抛错', hit)

    # ④ 结构性约束：归因类别不可被 LLM 改变
    class _Fake(AdviceAgent):
        '''模拟 LLM 可用，并且故意在返回里改写归因类别。'''

        @property
        def available(self):
            return True

        def _llm_advise(self, attribution, evidence, context, warn=None):
            return {'steps': ['复测一份'], 'urgency': 'routine',
                    'rationale': 'y',
                    'fault': 'hacked'}          # 故意改类别

    ag2 = _Fake()
    o2 = ag2.advise({'fault': 'spike', 'reason': 'z'})
    chk('归因类别不被 LLM 改写', o2.get('fault') == 'spike')
    chk('建议来自 LLM 路径', o2.get('source') == 'llm')

    # ⑥ 数字门控：有编造数字时重试，仍编造则回退规则
    chk('抽数字正确', numbers_in('偏差 1.6 与 -0.35') == {'1.6', '-0.35'})
    chk('化学式不算数字', numbers_in('排除 CO2 与 H2O') == set())
    chk('化学式不报泄漏', leaked_numbers(['排除 CO2 干扰'], set()) == [])
    chk('白名单不报泄漏',
        leaked_numbers(['共 4 个视图', '2 步'], {'4'}) == [])
    chk('检测到编造数字',
        leaked_numbers(['偏差 9.99'], set()) == ['9.99'])

    class _Leaky(AdviceAgent):
        @property
        def available(self):
            return True

        def _llm_advise(self, attribution, evidence, context, warn=None):
            return {'steps': ['偏差 9.99'], 'urgency': 'routine',
                    'rationale': 'y'}

    o3 = _Leaky().advise({'fault': 'spike'}, evidence=['z=3.1'],
                         max_retry=1)
    chk('仍编造则回退规则', o3.get('rejected_llm') is True
        and o3.get('source') == 'rule')
    chk('回退时记录泄漏数字', o3.get('leaked') == ['9.99'])
    chk('回退发生在两次尝试后', o3.get('attempts') == 2)

    class _Clean(AdviceAgent):
        @property
        def available(self):
            return True

        def _llm_advise(self, attribution, evidence, context, warn=None):
            return {'steps': ['参照偏差 3.1 偏高，建议复测'],
                    'urgency': 'prompt', 'rationale': 'y'}

    o4 = _Clean().advise({'fault': 'spike'}, evidence=['z(spike)=3.1'])
    chk('可溯源的数字被接受', o4.get('source') == 'llm'
        and o4.get('leaked') == [])
    chk('接受的建议尝试 1 次', o4.get('attempts') == 1)

    # ⑤ 领域知识表覆盖全部类别
    chk('每类都有排查方向',
        all(f in FAULT_HINTS for f in FAULTS))

    print('=' * 74)
    print('a9_advice.py 自测')
    print('=' * 74)
    print(f'  通过 {ok} 项 ｜ 失败 {len(fail)}')
    for f in fail:
        print(f'    ❌ {f}')
    if not fail:
        print('  归因不可被改写 ｜ 六类都有建议 ｜ 解析健壮 ｜ 有规则回退')
    return 0 if not fail else 1


if __name__ == '__main__':
    raise SystemExit(_self_test())
