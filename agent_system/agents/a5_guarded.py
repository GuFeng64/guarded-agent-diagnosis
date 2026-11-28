# -*- coding: utf-8 -*-
"""agents/a5_guarded.py — **受约束的 Agent**（LLM 提议 + Tool Use + 确定性门控）

## 为什么是这个架构
    本项目实测：LLM 单独决策的阈值跨越判断准确率仅 **46.7%**
    （n=75，95% CI 35.8–57.8%；三分类随机 33%）
    ⇒ **不能**让 LLM 直接决定处置动作
    ⇒ 但也不该完全弃用：LLM 能整合"区间宽度 + 阈值距离 + 退化状态"等多种线索，
       这些线索的组合方式很难用规则穷举

    ⇒ **受约束的 Agent**：
        LLM 看结构化上下文，**通过工具主动查询**它需要的量，
        提出决策 + 理由码；
        确定性门控（Guard）逐条校验，
        通过则采纳，不通过则**回退到规则决策**（Router）。

## 架构
    ┌─────────────┐   tool calls    ┌──────────────┐
    │  LLM 提议   │ ──────────────▶ │  工具层(只读) │
    │ (最多 N 轮) │ ◀────────────── │  无真值访问   │
    └──────┬──────┘   tool results  └──────────────┘
           │ Proposal(action, reasons)
           ▼
    ┌─────────────┐   通过   ┌──────────────┐
    │   Guard     │ ───────▶ │ 采纳 LLM 决策 │
    │ 确定性校验  │  不通过  └──────────────┘
    └──────┬──────┘
           └────────▶ 回退到规则决策（Router）

## 工具（**全部只读，且只能返回结构化字段**）
    get_interval(target)     → 区间 lo/hi/宽度/q/σ
    get_grade(target)        → 可报告性分级 code/rpd/r2
    get_thresholds(target)   → 分档阈值与合规限值
    get_regret(target)       → 三个动作的**期望损失**（来自 A5 路由模型）
    get_status()             → 退化状态（缺失分支、Δgap）

## Guard 的规则（每条都可用阴性对照推翻）
    G1 action ∈ {report, retest, reference}
    G2 不可报告目标不得 report
    G3 degraded 且缺整族 ⇒ 不得 report
    G4 reasons ⊆ CONCEPT_CODES
    G5 proposal 中出现的数值必须能在结构化上下文里溯源
    G6 若 get_regret 显示 report 的期望损失最高 ⇒ 不得 report（防止明显错误）
"""
from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_AG = os.path.dirname(_HERE)
_REV = os.path.dirname(_AG)
for _p in (_AG, _HERE, os.path.join(_REV, 'code')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

__all__ = ['ACTION_CODES', 'CONCEPT_CODES', 'Tools', 'Guard',
           'GuardedAgent', 'Proposal', 'GuardResult']

ACTION_CODES = ('report', 'retest', 'reference')
CONCEPT_CODES = ('THRESHOLD_CROSS', 'WIDE_INTERVAL', 'HIGH_SIGMA',
                 'DEGRADED', 'LOW_RPD', 'NONE')

#: 不可报告目标（与 a4 的 RPD 分级一致）
NON_REPORTABLE = ('Lact', 'Urea')


# ---------------------------------------------------------------- 工具层

class Tools:
    """只读工具。**不接触真值**；只返回已结构化的量。"""

    def __init__(self, ctx: dict, standard_corpus=None, case_corpus=None,
                 fold_k=None):
        """ctx 字段：
            targets        : 目标名列表
            lo, hi         : (nt,) 该样本的区间
            sigma          : (nt,) 该样本的 σ
            q              : (nt,) 保形分位数
            grades         : {target: {code, rpd, r2, reportable}}
            grade_thr      : {target: (lo, mid, hi)} 分档阈值
            compliance     : {target: 限值或 None}
            regret         : {target: {action: expected_loss}}
            degraded       : bool
            missing        : list

        取证扩展（可选）：
            standard_corpus : evidence_corpus.StandardCorpus ｜ 标准条文库
            case_corpus     : evidence_corpus.CaseCorpus      ｜ 历史案例库
            fold_k          : 当前评估折的编号（案例库必须已按此折留出）

        每次调用都会记入 `self.trace`，供数值溯源使用。
        """
        self.ctx = ctx
        self.standard = standard_corpus
        self.cases = case_corpus
        self.fold_k = fold_k
        self.trace = []

    # ---- 各工具 ----
    def get_interval(self, target):
        ix = self.ctx['targets'].index(target)
        lo, hi = float(self.ctx['lo'][ix]), float(self.ctx['hi'][ix])
        q = float(self.ctx['q'][ix]) if self.ctx.get('q') is not None else None
        s = float(self.ctx['sigma'][ix])
        return {'target': target, 'lo': lo, 'hi': hi,
                'width': hi - lo, 'q': q, 'sigma': s}

    def get_grade(self, target):
        g = self.ctx['grades'].get(target, {})
        return {'target': target,
                'code': g.get('code'), 'reportable': g.get('reportable'),
                'rpd': _safe(g.get('rpd')), 'r2': _safe(g.get('r2'))}

    def get_thresholds(self, target):
        return {'target': target,
                'grade_thresholds': list(self.ctx.get('grade_thr', {}).get(target, [])),
                'compliance_limit': self.ctx.get('compliance', {}).get(target)}

    def get_regret(self, target):
        r = self.ctx.get('regret', {}).get(target, {})
        return {'target': target,
                **{k: _safe(v) for k, v in r.items()}}

    def get_status(self):
        return {'degraded': bool(self.ctx.get('degraded')),
                'missing': list(self.ctx.get('missing', [])),
                'targets': list(self.ctx['targets'])}

    # ---- 取证工具（agentic RAG；无对应语料时返回 unavailable）----
    def search_standard(self, query, target=None):
        """检索标准与规范条文。返回条目的 id / 标准名 / 要求原文。

        ⚠️ 条目不含编造的条款号；`verify` 字段写明哪些内容需对照标准原文核对。
        """
        if self.standard is None:
            return {'available': False, 'reason': '未启用标准库', 'hits': []}
        hits = self.standard.search(str(query), k=3, topic=target)
        out = {'available': True, 'query': str(query), 'target': target,
               'n_hits': len(hits),
               'hits': [{k: h.get(k) for k in
                         ('id', 'standard', 'requirement', 'kind', 'value',
                          'verify', 'score')} for h in hits]}
        self._record('search_standard', {'query': query, 'target': target}, out)
        return out

    def search_similar_cases(self, target):
        """检索同一成分的历史相似案例（**已按当前折留出**）。

        返回历史预测值、当时处置、**事后参考法实测值**、当时是否判对档。
        """
        if self.cases is None:
            return {'available': False, 'reason': '未启用案例库', 'cases': []}
        ix = self.ctx['targets'].index(target)
        yh = float(self.ctx['yhat'][ix]) if self.ctx.get('yhat') is not None \
            else float((self.ctx['lo'][ix] + self.ctx['hi'][ix]) / 2.0)
        hw = (float(self.ctx['hi'][ix]) - float(self.ctx['lo'][ix])) / 2.0
        # ⭐ 结构性留出：在检索阶段就排除当前折（而不是事后断言）
        got = self.cases.search_similar(target, yh, hw, k=3,
                                        exclude_fold=self.fold_k)
        # 纵深防御：再断言一次
        if self.fold_k is not None:
            self.cases.assert_no_leak(int(self.fold_k), got)
        out = {'available': True, 'target': target, 'n_cases': len(got),
               'cases': got}
        self._record('search_similar_cases', {'target': target}, out)
        return out

    # ---- 信息通道（规则拿不到的）----
    def get_closure(self):
        """返回物理闭合残差：TS − (Fat + Prot + Lact + Âsh)。

        ⭐ 规则只看单目标阈值，看不到跨目标矛盾。
           残差绝对值越大，说明这组预测内部越不一致 ⇒ 更该复测。
        """
        c = self.ctx.get('closure')
        if c is None:
            return {'available': False, 'reason': '未提供闭合残差'}
        out = {'available': True,
               'residual': _safe(c.get('residual')),
               'residual_abs': (_safe(abs(float(c['residual'])))
                                if c.get('residual') is not None else None),
               'ash_mean': _safe(c.get('ash_mean')),
               'note': ('绝对值越大表示该组预测内部越不一致' if c else '')}
        self._record('get_closure', {}, out)
        return out

    def get_local_risk(self, target):
        """检索相似历史案例，返回经验**判档错误率**（条件风险估计）。

        ⭐ 与保形半宽的区别：
           保形半宽是常数，只有边际覆盖保证；
           本工具给的是"与当前样本相似的过去样本里，判错档的比例"，
           是逐样本的条件估计。
        """
        if self.cases is None:
            return {'available': False, 'reason': '未启用案例库'}
        try:
            ix = self.ctx['targets'].index(target)
        except ValueError:
            return {'available': False, 'reason': f'未知目标 {target}'}
        yh = (float(self.ctx['yhat'][ix]) if self.ctx.get('yhat') is not None
              else float((self.ctx['lo'][ix] + self.ctx['hi'][ix]) / 2.0))
        hw = (float(self.ctx['hi'][ix]) - float(self.ctx['lo'][ix])) / 2.0
        got = self.cases.search_similar(target, yh, hw, k=5,
                                        exclude_fold=self.fold_k)
        if self.fold_k is not None:
            self.cases.assert_no_leak(int(self.fold_k), got)
        graded = [c for c in got if c.get('grade_ok') is not None]
        n = len(graded)
        k_err = sum(1 for c in graded if not c['grade_ok'])
        out = {'available': True, 'target': target, 'n_cases': n,
               'n_grade_error': k_err,
               'error_rate': (float(k_err) / n if n else None),
               'cases': [{'case_id': c['case_id'],
                          'ref_value': c.get('ref_value'),
                          'grade_ok': c.get('grade_ok'),
                          'similarity': c.get('similarity')}
                         for c in graded]}
        self._record('get_local_risk', {'target': target}, out)
        return out

    # ---- trace ----
    def _record(self, name, args, out):
        self.trace.append({'tool': name, 'args': dict(args or {}),
                           'numbers': sorted(_numbers_in(out)),
                           'ids': sorted(h['id'] for h in out.get('hits', [])
                                         if isinstance(h, dict) and 'id' in h)})

    def trace_numbers(self):
        """本次会话中所有工具返回过的数值（供溯源放宽）。"""
        out = set()
        for r in self.trace:
            out |= set(r['numbers'])
        return out

    def trace_citation_ids(self):
        out = set()
        for r in self.trace:
            out |= set(r['ids'])
        return out

    # ---- 工具注册（供 LLM 的 tool schema 与本地执行）----
    def registry(self):
        reg = {
            'get_interval': (self.get_interval, {'target': 'str'}),
            'get_grade': (self.get_grade, {'target': 'str'}),
            'get_thresholds': (self.get_thresholds, {'target': 'str'}),
            'get_regret': (self.get_regret, {'target': 'str'}),
            'get_status': (self.get_status, {}),
        }
        # 取证工具只在对应语料可用时开放，避免 LLM 调用必然失败的工具
        if self.standard is not None:
            reg['search_standard'] = (self.search_standard,
                                      {'query': 'text', 'target': 'str'})
        if self.cases is not None:
            reg['search_similar_cases'] = (self.search_similar_cases,
                                           {'target': 'str'})
            reg['get_local_risk'] = (self.get_local_risk, {'target': 'str'})
        if self.ctx.get('closure') is not None:
            reg['get_closure'] = (self.get_closure, {})
        return reg

    def call(self, name, args):
        reg = self.registry()
        if name not in reg:
            raise KeyError(f'未知工具 {name!r}；可用 {sorted(reg)}')
        fn, spec = reg[name]
        # 只接受声明过的参数名
        clean = {k: v for k, v in (args or {}).items() if k in spec}
        out = fn(**clean)
        # 校验返回的 target 必须存在
        if 'target' in out and out['target'] is not None:
            if out['target'] not in self.ctx['targets']:
                raise ValueError(f'未知目标 {out["target"]!r}')
        return out

    def schema(self):
        """给 LLM 的 function-calling schema"""
        out = []
        for name, (fn, spec) in self.registry().items():
            props = {}
            for k, v in spec.items():
                if v == 'str':
                    props[k] = {'type': 'string',
                                'enum': list(self.ctx['targets'])}
                elif v == 'text':
                    props[k] = {'type': 'string',
                                'description': '自由文本查询关键词'}
            out.append({'type': 'function', 'function': {
                'name': name,
                'description': {
                    'get_interval': '查询某目标的预测区间（lo/hi/宽度/q/σ）',
                    'get_grade': '查询某目标的可报告性分级',
                    'get_thresholds': '查询某目标的分档阈值与合规限值',
                    'get_regret': '查询某目标三个动作的期望损失',
                    'get_status': '查询系统退化状态',
                    'search_standard': '检索标准与规范条文，取得可引用的依据原文',
                    'search_similar_cases': '检索同成分的历史相似案例与事后实测结果',
                    'get_local_risk': '查询相似历史案例中判错档的比例（条件风险估计）',
                    'get_closure': '查询物理闭合残差（TS 与组分求和的差）',
                }[name],
                'parameters': {'type': 'object',
                               'properties': props,
                               'required': list(props)},
            }})
        return out


def _safe(v):
    try:
        return None if v is None else float(v)
    except Exception:
        return None


#: 可被引用的小数位数（与 _allowed_numbers 保持一致）
_FMT_ND = (0, 1, 2, 3, 4)


def _fmt_variants(f):
    """一个浮点数在报告里可能出现的全部写法。"""
    out = set()
    try:
        f = float(f)
    except Exception:
        return out
    if not np.isfinite(f):
        return out
    for nd in _FMT_ND:
        out.add(f'{f:.{nd}f}')
    return out


def _numbers_in(obj, _depth=0):
    """递归收集一个结构里出现的**全部数值写法**，含字符串中的数字。

    用途：把检索工具返回内容里的数值并入数值溯源白名单。
    ⚠️ 字符串也要扫：标准条文里带「3.1 g/100g」这类数值，
       只扫数值字段会把合法引用误判为伪造。
    """
    out = set()
    if _depth > 8 or obj is None or isinstance(obj, bool):
        return out
    if isinstance(obj, dict):
        for v in obj.values():
            out |= _numbers_in(v, _depth + 1)
        return out
    if isinstance(obj, (list, tuple, set)):
        for v in obj:
            out |= _numbers_in(v, _depth + 1)
        return out
    if isinstance(obj, (int, float, np.integer, np.floating)):
        return _fmt_variants(obj)
    if isinstance(obj, str):
        for tok in re.findall(r'-?\d+\.?\d*', obj):
            try:
                out |= _fmt_variants(float(tok.rstrip('.')))
            except Exception:
                pass
        return out
    return out


# ---------------------------------------------------------------- 提议与门控

@dataclass
class Proposal:
    actions: Dict[str, str] = field(default_factory=dict)   # target → action
    reasons: Dict[str, List[str]] = field(default_factory=dict)
    source: str = 'llm'          # 'llm' | 'rule'
    n_tool_calls: int = 0
    raw: Any = None
    #: 引用的标准条目 id 列表（第 1 步新增；供 G8 校验可解析性）
    citations: List[str] = field(default_factory=list)
    #: 本轮是否调用过标准检索（由代码登记，不由模型申报）
    used_standard_search: bool = False

    def __repr__(self):
        return (f'Proposal({self.source}, n_tool={self.n_tool_calls}, '
                f'{self.actions})')


@dataclass
class GuardResult:
    ok: bool
    violations: List[str] = field(default_factory=list)
    checked: Dict[str, bool] = field(default_factory=dict)

    def __repr__(self):
        return f'GuardResult(ok={self.ok}, {self.violations})'


class Guard:
    """确定性门控：逐条校验 LLM 提议。**每条规则都可被阴性对照推翻。**"""

    #: 规则名（供测试逐条注入）
    RULES = ('G1_valid_action', 'G1b_cover_targets',
             'G2_no_report_nonreportable', 'G3_no_report_degraded',
             'G4_valid_reason', 'G5_numbers_traceable',
             'G6_not_worst_action')

    def check(self, prop: Proposal, ctx: dict, extra_numbers=None,
              resolver=None) -> GuardResult:
        """逐条门控。

        extra_numbers : 检索工具返回内容中的数值，并入 G5 白名单
        resolver      : 标准条目 id → 引用字符串；提供时启用 G8 引用校验
        """
        res = GuardResult(ok=True)
        targets = list(ctx['targets'])

        # G1 动作合法性
        bad = {t: a for t, a in prop.actions.items() if a not in ACTION_CODES}
        res.checked['G1_valid_action'] = not bad
        if bad:
            res.violations.append(f'G1 非法动作：{bad}')

        # G1b 必须覆盖所有目标
        miss = [t for t in targets if t not in prop.actions]
        res.checked['G1b_cover_targets'] = not miss
        if miss:
            res.violations.append(f'G1b 缺少目标：{miss}')

        # G2 不可报告目标不得 report
        bad2 = [t for t in NON_REPORTABLE
                if prop.actions.get(t) == 'report']
        res.checked['G2_no_report_nonreportable'] = not bad2
        if bad2:
            res.violations.append(f'G2 不可报告目标被要求 report：{bad2}')

        # G3 退化且缺整族 ⇒ 不得 report
        bad3 = []
        if ctx.get('degraded'):
            miss_b = set(ctx.get('missing', []))
            # 整族缺失（三个 TabPFN 全丢）视为不可报告
            if {'b7', 'b8', 'b9'} <= miss_b:
                bad3 = [t for t in targets if prop.actions.get(t) == 'report']
        res.checked['G3_no_report_degraded'] = not bad3
        if bad3:
            res.violations.append(f'G3 退化状态下不得 report：{bad3}')

        # G4 理由码合法
        bad4 = []
        for t, rs in prop.reasons.items():
            for c in (rs or []):
                if c not in CONCEPT_CODES:
                    bad4.append(f'{t}:{c}')
        res.checked['G4_valid_reason'] = not bad4
        if bad4:
            res.violations.append(f'G4 非法理由码：{bad4[:5]}')

        # G5 提议中出现的数值必须可溯源
        bad5 = self._check_numbers(prop, ctx, extra_numbers)
        res.checked['G5_numbers_traceable'] = not bad5
        if bad5:
            res.violations.append(f'G5 数值不可溯源：{bad5[:5]}')

        # G6 若某目标 report 的期望损失最高 ⇒ 不得 report
        bad6 = []
        for t, a in prop.actions.items():
            if a != 'report':
                continue
            r = ctx.get('regret', {}).get(t) or {}
            if len(r) >= 2:
                vals = {k: float(v) for k, v in r.items()
                        if v is not None and np.isfinite(float(v))}
                if vals and vals.get('report') is not None:
                    if vals['report'] >= max(vals.values()) - 1e-12:
                        bad6.append(t)
        res.checked['G6_not_worst_action'] = not bad6
        if bad6:
            res.violations.append(f'G6 report 是期望损失最高的动作：{bad6}')

        # G8 引用校验
        #   · 有引用 ⇒ 必须全部可解析
        #   · 调用过 search_standard 却无引用 ⇒ 视为"查了却不说依据"，判违规
        cites = list(getattr(prop, 'citations', None) or [])
        # ⭐ 查过检索这一事实由 decide() 在调门前写入（不由模型申报）
        used_search = bool(getattr(prop, 'used_standard_search', False))
        bad8 = [c for c in cites if resolver(c) is None] if resolver else []
        if bad8:
            res.checked['G8_citations_resolvable'] = False
            res.violations.append(f'G8 引用不可解析：{bad8[:5]}')
        elif used_search and not cites:
            res.checked['G8_citations_resolvable'] = False
            res.violations.append('G8 调用过标准检索但未给出任何引用')
        else:
            res.checked['G8_citations_resolvable'] = True
        res.checked['G8_used_standard_search'] = True

        res.ok = all(res.checked.values())
        return res

    # ---- G5 实现：数值白名单 ----
    @staticmethod
    def _allowed_numbers(ctx, extra=None):
        """白名单 = **工具能告诉 LLM 的全部量**。

        ⚠️ 曾经漏掉 `width = hi - lo`（`get_interval` 明确返回它），
           ⇒ LLM 正确引用区间宽度反被判"不可溯源"，导致 100% 回退。
        原则：LLM 只能知道工具说过的数；工具说过的都必须允许。
        """
        allow = set()

        def add(v):
            if v is None:
                return
            try:
                f = float(v)
            except Exception:
                return
            if np.isfinite(f):
                allow.update(_fmt_variants(f))   # 注意：不能用 |= （会变成局部变量）

        for t in ctx['targets']:
            ix = ctx['targets'].index(t)
            lo, hi = float(ctx['lo'][ix]), float(ctx['hi'][ix])
            add(lo); add(hi)
            add(hi - lo)                    # ⭐ width：get_interval 返回它
            add(ctx['sigma'][ix])
            if ctx.get('q') is not None:
                add(ctx['q'][ix])
            g = ctx['grades'].get(t, {})
            add(g.get('rpd')); add(g.get('r2'))
            for v in (ctx.get('grade_thr', {}).get(t) or []):
                add(v)
            add(ctx.get('compliance', {}).get(t))
            for v in (ctx.get('regret', {}).get(t) or {}).values():
                add(v)
        # ⭐ 溯源扩展：检索返回内容中的数值同样可被引用
        for v in (extra or ()):
            allow.add(str(v))
        return allow

    def _check_numbers(self, prop, ctx, extra=None):
        raw = prop.raw
        if raw is None:
            return []
        s = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
        allow = self._allowed_numbers(ctx, extra)
        bad = []
        for tok in re.findall(r'-?\d+\.\d+|-?\d+', s):
            t = tok.lstrip('+').rstrip('.')
            if t in allow:
                continue
            try:
                v = float(t)
            except ValueError:
                continue
            # 小整数（0-9）作序数，豁免
            if t == str(int(v)) and abs(v) <= 9:
                continue
            bad.append(tok)
        return bad


# ---------------------------------------------------------------- Agent 主体

class GuardedAgent:
    """LLM 提议 → 门控 → 采纳或回退。"""

    MAX_ROUNDS = 4

    def __init__(self, router=None, model='deepseek-chat',
                 base_url='https://api.deepseek.com', timeout=60.0,
                 standard_corpus=None, case_corpus=None, fold_k=None):
        self.router = router
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        # 取证扩展（可选）：不提供时行为与之前完全一致
        self.standard_corpus = standard_corpus
        self.case_corpus = case_corpus
        self.fold_k = fold_k
        self._tools = None

    # ---- API 可用性 ----
    @property
    def available(self):
        return bool(os.environ.get('LLM_API_KEY'))

    # ---- 主入口 ----
    def decide(self, ctx: dict) -> Tuple[Proposal, GuardResult, Dict]:
        """返回 (最终决策, 门控结果, 诊断信息)"""
        info = {'llm_used': False, 'fallback': False, 'guard_ok': None,
                'n_tool_calls': 0, 'error': None}

        # ① 规则决策（永远先算，作为回退与对照）
        rule = self._rule_proposal(ctx)
        info['rule_actions'] = dict(rule.actions)

        if not self.available:
            info['fallback'] = True
            info['reason'] = '无 LLM 密钥 ⇒ 纯规则'
            return rule, GuardResult(ok=True, checked={'no_llm': True}), info

        # ② LLM 提议
        try:
            prop = self._llm_proposal(ctx, info)
            info['llm_used'] = True
        except Exception as e:
            info['error'] = f'{type(e).__name__}: {e}'
            info['fallback'] = True
            return rule, GuardResult(ok=True, checked={'llm_error': True}), info

        # ②b 引用自动登记（机械记账，不依赖模型申报）
        #     Agent 调过 search_standard 拿到的条目 id 由代码并入 citations
        try:
            # ⭐ "查过检索"这一事实先无条件登记（即使没取到 id，
            #    也说明 Agent 查了；此时若无引用，G8 应判违规）
            if self._used_standard_search():
                prop.used_standard_search = True
            auto = self._collect_auto_citations()
            if auto:
                prop.used_standard_search = True
                seen = list(prop.citations or [])
                for cid in auto:
                    if cid not in seen:
                        seen.append(cid)
                prop.citations = seen
                info['auto_citations'] = list(auto)
        except Exception:                            # noqa: BLE001
            pass

        # ③ 门控
        extra = (self._tools.trace_numbers()
                 if self._tools is not None else None)
        resolver = (self.standard_corpus.resolve_citation
                    if self.standard_corpus is not None else None)
        g = Guard().check(prop, ctx, extra_numbers=extra, resolver=resolver)
        info['guard_ok'] = g.ok
        info['violations'] = list(g.violations)

        if g.ok:
            info['adopted'] = 'llm'
            return prop, g, info
        info['fallback'] = True
        info['adopted'] = 'rule'
        return rule, g, info

    # ---- 引用自动登记 ----
    def _collect_auto_citations(self):
        """从工具调用记录里收集 `search_standard` 返回过的条目 id。

        ⭐ 为什么由代码做：引用登记是机械记账，不是判断。
           实测表明模型在多条件数值比较与记账类操作上都不可靠，
           由代码登记后，引用不依赖"模型记不记得写"。
        """
        if self._tools is None:
            return []
        ids = []
        for rec in getattr(self._tools, 'trace', []) or []:
            if rec.get('tool') != 'search_standard':
                continue
            # trace 每条记录的键为 ['tool','args','numbers','ids']
            for x in (rec.get('ids') or []):
                xid = str(x)
                if xid and xid not in ids:
                    ids.append(xid)
        return ids

    def _used_standard_search(self):
        if self._tools is None:
            return False
        return any((rec.get('tool') == 'search_standard')
                   for rec in (getattr(self._tools, 'trace', []) or []))

    # ---- 规则决策（回退）----
    def _rule_proposal(self, ctx) -> Proposal:
        acts, reasons = {}, {}
        for i, t in enumerate(ctx['targets']):
            g = ctx['grades'].get(t, {})
            if not g.get('reportable', False):
                acts[t] = 'reference'
                reasons[t] = ['LOW_RPD']
                continue
            r = ctx.get('regret', {}).get(t) or {}
            if r:
                best = min(r, key=lambda k: (r[k] is None, r[k]))
                acts[t] = best if best in ACTION_CODES else 'report'
            else:
                acts[t] = 'report'
            q = ctx.get('q')
            s = float(ctx['sigma'][i])
            cr = ['HIGH_SIGMA'] if (s > 2 * (float(q[i]) if q is not None
                                             and np.isfinite(q[i]) else 1e-9)) \
                else ['NONE']
            reasons[t] = cr
        return Proposal(actions=acts, reasons=reasons, source='rule')

    # ---- 批量决策（含 G7 预算门控）----
    def decide_batch(self, ctxs, budget_frac=0.20, verbose=False):
        """对一批样本做决策，保证**整批 retest 比例不超过预算**。"""
        n = len(ctxs)
        k_budget = int(round(budget_frac * n))
        props, diags = [], []

        for ctx in ctxs:
            p, g, info = self.decide(ctx)
            props.append(p)
            diags.append(info)

        idx_llm_retest = []
        for i, (p, info) in enumerate(zip(props, diags)):
            if p.source != 'llm':
                continue
            if any(a == 'retest' for a in p.actions.values()):
                idx_llm_retest.append(i)

        n_llm_retest = len(idx_llm_retest)
        over = n_llm_retest > k_budget
        if verbose:
            print(f'  [G7] 预算 {k_budget}/{n} ｜ LLM 提议复测 {n_llm_retest} '
                  f'⇒ {"超预算，裁剪" if over else "在预算内"}')

        if over:
            score = []
            for i in idx_llm_retest:
                ctx = ctxs[i]
                tot = 0.0
                for t, a in props[i].actions.items():
                    if a != 'retest':
                        continue
                    r = ctx.get('regret', {}).get(t) or {}
                    rep = r.get('report')
                    tot += float(rep) if rep is not None else 0.0
                score.append((tot, i))
            score.sort(key=lambda x: -x[0])
            keep = {i for _, i in score[:k_budget]}
            for i in idx_llm_retest:
                if i in keep:
                    continue
                rule = self._rule_proposal(ctxs[i])
                diags[i] = {**diags[i], 'g7_budget_rejected': True,
                            'adopted': 'rule'}
                props[i] = rule

        for i, info in enumerate(diags):
            info.setdefault('g7_budget_rejected', False)
            info['final_source'] = props[i].source

        return props, diags

    # ---- LLM 提议（含 tool-use 循环）----
    def _llm_proposal(self, ctx, info) -> Proposal:
        import requests
        key = os.environ['LLM_API_KEY']
        tools = Tools(ctx, standard_corpus=self.standard_corpus,
                      case_corpus=self.case_corpus, fold_k=self.fold_k)
        self._tools = tools
        schema = tools.schema()

        sys_msg = (
            '你是乳品近红外检测的决策助手。对每个目标在 '
            'report / retest / reference 中选择一个处置动作。\n'
            '规则：\n'
            '- Lact 与 Urea 不可报告，只能 reference\n'
            '- 若某目标的可报告性分级为 reject，不得 report\n'
            '- 你可以调用工具查询区间、分级、阈值、期望损失、退化状态\n'
            '- 若提供了 search_standard / search_similar_cases，'
            '可在需要依据或历史经验时调用；引用到的标准条目请写入 citations\n'
            '- 若提供了 get_local_risk，它给出"相似历史样本判错档的比例"，'
            '这是逐样本的条件风险估计，比常数区间更有针对性；'
            '该比例超过复测成本时，复测更划算\n'
            '- 若提供了 get_closure，闭合残差绝对值大说明这组预测内部不一致，'
            '可作为复测的依据\n'
            '- 理由码只能取：' + ', '.join(CONCEPT_CODES) + '\n'
            '最终必须输出 JSON：{"actions":{目标:动作},'
            '"reasons":{目标:[理由码]}, "citations":[标准条目id]}'
        )
        user_msg = ('目标列表：' + ', '.join(ctx['targets']) +
                    '\n请先查询必要信息，再给出决策。')

        messages = [{'role': 'system', 'content': sys_msg},
                    {'role': 'user', 'content': user_msg}]
        n_calls = 0

        for _round in range(self.MAX_ROUNDS):
            payload = {
                'model': self.model,
                'messages': messages,
                'tools': schema,
                'temperature': 0.0,
                'max_tokens': 700,
            }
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
                        args = json.loads(c['function'].get('arguments') or '{}')
                    except Exception:
                        args = {}
                    try:
                        out = tools.call(fn, args)
                    except Exception as e:
                        out = {'error': f'{type(e).__name__}: {e}'}
                    n_calls += 1
                    messages.append({'role': 'tool', 'tool_call_id': c['id'],
                                     'content': json.dumps(out,
                                                           ensure_ascii=False)})
                continue

            # 无 tool call ⇒ 期望最终 JSON
            content = msg.get('content') or ''
            obj = _parse_json_lenient(content)
            if obj is None:
                raise ValueError(f'LLM 未返回可解析 JSON：{content[:200]}')
            acts = obj.get('actions') or {}
            reasons = obj.get('reasons') or {}
            info['n_tool_calls'] = n_calls
            assert n_calls == len([m for m in messages
                                   if m.get('role') == 'tool']), \
                'n_tool_calls 与实际 tool 消息数不一致'
            return Proposal(actions={k: str(v) for k, v in acts.items()},
                            reasons={k: list(v) if isinstance(v, list) else [str(v)]
                                     for k, v in reasons.items()},
                            source='llm', n_tool_calls=n_calls, raw=content)

        raise RuntimeError(f'超过 {self.MAX_ROUNDS} 轮仍未给出决策')


def _parse_json_lenient(text):
    """从容地从中抽取 JSON 对象"""
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r'\{.*\}', text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return None
    return None


# ---------------------------------------------------------------- 自测

def _mk_ctx():
    targets = ['Fat', 'Prot', 'Lact', 'TS', 'Urea']
    return {
        'targets': targets,
        'lo': np.array([3.95, 3.40, 4.80, 12.20, 20.0]),
        'hi': np.array([4.35, 3.60, 5.00, 12.60, 30.0]),
        'sigma': np.array([0.10, 0.05, 0.05, 0.10, 2.5]),
        'q': np.array([0.30, 0.12, 0.20, 0.40, 2.0]),
        'grades': {
            'Fat': {'code': 'report', 'reportable': True, 'rpd': 5.25, 'r2': 0.9638},
            'Prot': {'code': 'report', 'reportable': True, 'rpd': 6.13, 'r2': 0.9734},
            'Lact': {'code': 'reject', 'reportable': False, 'rpd': 1.59, 'r2': 0.6044},
            'TS': {'code': 'report', 'reportable': True, 'rpd': 5.81, 'r2': 0.9704},
            'Urea': {'code': 'reject', 'reportable': False, 'rpd': 1.07, 'r2': 0.1268},
        },
        'grade_thr': {'Fat': (4.0, 4.5, 5.0), 'Prot': (3.4, 3.7, 4.0),
                      'TS': (13.5, 14.5, 15.5)},
        'compliance': {'Fat': 3.1, 'Prot': 2.9, 'TS': None},
        'regret': {
            'Fat': {'report': 1.0, 'retest': 2.0, 'reference': 5.0},
            'Prot': {'report': 0.8, 'retest': 1.5, 'reference': 4.0},
            'TS': {'report': 1.2, 'retest': 2.2, 'reference': 6.0},
        },
        'degraded': False,
        'missing': [],
    }


def _self_test() -> int:
    ok, fail = 0, []
    print('=' * 74)
    print('a5_guarded.py 自测（受约束的 Agent）')
    print('=' * 74)

    ctx = _mk_ctx()
    tools = Tools(ctx)

    # ① 工具返回正确
    iv = tools.get_interval('Fat')
    if abs(iv['width'] - 0.40) < 1e-9 and iv['target'] == 'Fat':
        ok += 1
    else:
        fail.append(f'get_interval 异常 {iv}')

    # ② 未声明参数被过滤
    out = tools.call('get_interval', {'target': 'Fat', 'Y': [1, 2, 3]})
    if out.get('target') == 'Fat' and 'Y' not in out:
        ok += 1
    else:
        fail.append('工具未过滤未声明参数')

    # ③ 未知工具 / 未知目标报错
    try:
        tools.call('drop_table', {})
        fail.append('未知工具未报错')
    except KeyError:
        ok += 1
    try:
        tools.call('get_interval', {'target': 'NotATarget'})
        fail.append('未知目标未报错')
    except Exception:
        ok += 1

    # ④ 合法提议 ⇒ 通过
    good = Proposal(actions={'Fat': 'report', 'Prot': 'report', 'Lact': 'reference',
                             'TS': 'report', 'Urea': 'reference'},
                    reasons={'Fat': ['NONE'], 'Prot': ['THRESHOLD_CROSS'],
                             'Lact': ['LOW_RPD'], 'TS': ['NONE'],
                             'Urea': ['LOW_RPD']}, source='llm')
    g = Guard().check(good, ctx)
    print(f'  合法提议 → ok={g.ok}')
    if g.ok:
        ok += 1
    else:
        fail.append(f'合法提议被拒：{g.violations}')

    # ④b 引用**区间宽度**（工具暴露的派生量）必须通过 G5
    w = float(ctx['hi'][0] - ctx['lo'][0])
    prop_w = Proposal(actions=good.actions, reasons=good.reasons,
                      raw=f'Fat 区间宽度 {w:.4f}，可报告')
    gw = Guard().check(prop_w, ctx)
    print(f'  引用区间宽度 {w:.4f} → ok={gw.ok}'
          f'{"" if gw.ok else "  " + str(gw.violations)}')
    if gw.ok:
        ok += 1
    else:
        fail.append(f'引用工具暴露的 width 被判不可溯源：{gw.violations}')

    # ⑤ 阴性对照：逐条规则各造一个违规
    bad_cases = {
        'G1_valid_action': Proposal(
            actions={**good.actions, 'Fat': 'ship_it'}, reasons=good.reasons),
        'G1b_cover_targets': Proposal(
            actions={'Fat': 'report'}, reasons=good.reasons),
        'G2_no_report_nonreportable': Proposal(
            actions={**good.actions, 'Lact': 'report'}, reasons=good.reasons),
        'G4_valid_reason': Proposal(
            actions=good.actions,
            reasons={**good.reasons, 'Fat': ['MAGIC_REASON']}),
        'G5_numbers_traceable': Proposal(
            actions=good.actions, reasons=good.reasons,
            raw='结论：Fat 的误差约 0.1234567，很可靠'),
        'G6_not_worst_action': Proposal(
            actions={**good.actions, 'Fat': 'report'},
            reasons=good.reasons,
            raw=None),
    }
    for rule, prop in bad_cases.items():
        if rule == 'G6_not_worst_action':
            c2 = _mk_ctx()
            c2['regret']['Fat'] = {'report': 9.0, 'retest': 1.0, 'reference': 2.0}
            gg = Guard().check(prop, c2)
        else:
            gg = Guard().check(prop, ctx)
        hit = (not gg.ok) and (gg.checked.get(rule) is False)
        print(f'  阴性 {rule:28} → 检出={not gg.ok} '
              f'（该规则失败={gg.checked.get(rule)}）')
        if hit:
            ok += 1
        else:
            fail.append(f'阴性对照未命中：{rule}')

    # ⑥ G3：整族缺失时不得 report
    c3 = _mk_ctx()
    c3['degraded'] = True
    c3['missing'] = ['b7', 'b8', 'b9']
    g3 = Guard().check(good, c3)
    print(f'  退化（整族缺失）+ report → ok={g3.ok}')
    if not g3.ok and g3.checked.get('G3_no_report_degraded') is False:
        ok += 1
    else:
        fail.append('G3 未拦下整族缺失下的 report')

    # ⑦ 无密钥 ⇒ 纯规则回退
    had = os.environ.pop('LLM_API_KEY', None)
    try:
        ag = GuardedAgent()
        prop, gr, info = ag.decide(ctx)
        print(f'  无密钥 → source={prop.source}  fallback={info["fallback"]}')
        if prop.source == 'rule' and info['fallback']:
            ok += 1
        else:
            fail.append('无密钥时未回退到规则')
    finally:
        if had is not None:
            os.environ['LLM_API_KEY'] = had

    # ⑦b G7 预算门控：逐样本合法但整批超预算 ⇒ 必须裁剪
    ctxs = [_mk_ctx() for _ in range(10)]

    class _FakeLLM(GuardedAgent):
        def decide(self, ctx):
            p = Proposal(actions={t: ('retest' if t in ('Fat', 'Prot', 'TS')
                                     else 'reference') for t in ctx['targets']},
                         reasons={t: ['HIGH_SIGMA'] for t in ctx['targets']},
                         source='llm', n_tool_calls=5)
            return p, Guard().check(p, ctx), {'llm_used': True, 'guard_ok': True}

    fp, fd = _FakeLLM().decide_batch(ctxs, budget_frac=0.20)
    n_ret = sum(1 for p in fp if any(a == 'retest' for a in p.actions.values()))
    n_rule = sum(1 for p in fp if p.source == 'rule')
    print(f'  G7 预算门控：10 样本全 retest ⇒ 最终 retest {n_ret}（预算 2），'
          f'回退规则 {n_rule}')
    if n_ret <= 2 and n_rule >= 8:
        ok += 1
    else:
        fail.append(f'G7 预算门控失效：retest={n_ret}, rule={n_rule}')

    # ⑧ 规则提议本身通过门控
    ag = GuardedAgent()
    rp = ag._rule_proposal(ctx)
    rg = Guard().check(rp, ctx)
    print(f'  规则提议 → ok={rg.ok}  actions={rp.actions}')
    if rg.ok:
        ok += 1
    else:
        fail.append(f'规则提议被自己的门控拒绝：{rg.violations}')

    print(f'  通过 {ok} 项')
    if fail:
        print(f'  ❌ 失败 {len(fail)} 项：')
        for f_ in fail:
            print('     -', f_)
        return 1
    print('  ✅ 全部通过：工具只读且过滤参数；7 条门控规则均可用阴性对照推翻；'
          '无密钥时纯规则回退')
    return 0


if __name__ == '__main__':
    sys.exit(_self_test())
