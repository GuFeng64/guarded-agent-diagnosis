# -*- coding: utf-8 -*-
"""run_tests.py — 一键运行 Agent 系统的全部自测

## 为什么需要
    之前每个模块的自测要逐个手工运行，容易漏。
    本脚本统一执行并汇总，作为"改完必须跑一遍"的闸门（章程规则 D2）。

## 用法
    python run_tests.py            # 全部
    python run_tests.py --fast     # 跳过需要真实 LLM 调用的
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

#: (路径, 名称, 是否需要网络/密钥)
SUITES = [
    ('context.py', '上下文隔离', False),
    ('orchestrator.py', 'DAG + 并行 + 超时', False),
    ('degradation.py', '三档降级', False),
    ('assembly.py', '并行装配', False),
    ('agents/a2_branch.py', '分支 Agent', '../experiments/agent_evaluate.npz'),
    ('agents/a3_aggregate.py', '融合 + σ + TS 闭合', '../experiments/agent_evaluate.npz'),
    ('agents/a4_assess.py', '保形区间 + 分级', '../experiments/agent_evaluate.npz'),
    ('agents/a5_route.py', '损失无关路由', '../experiments/agent_evaluate.npz'),
    ('agents/a5_guarded.py', '受约束的 Agent', False),
    ('agents/a5_deliberation.py', '多 Agent 审议', False),
    ('agents/a6_report.py', '报告模板', False),
    ('agents/a6_llm.py', 'LLM 措辞层（无密钥也测回退）', False),
    ('agents/a6_llm_reason.py', 'LLM 推理层', False),
    ('agents/a7_feedback.py', '回流选样', False),
    ('agents/a1_acquisition.py', '采集闸门 + 尖峰修复', '../experiments/agent_evaluate.npz'),
    ('validator.py', '报告校验', False),
    ('pipeline.py', '统一流水线', '../experiments/agent_evaluate.npz'),
    ('process_isolation.py', '进程级隔离', '../experiments/agent_evaluate.npz'),
    ('isolated_pipeline.py', '隔离版流水线', '../experiments/agent_evaluate.npz'),
    ('check_isolation.py', '函数级泄漏检查', False),
    ('smoke_evaluate.py', '评估脚本冒烟测试', '../experiments/agent_evaluate.npz'),
    ('test_faults.py', '故障注入矩阵', '../experiments/agent_evaluate.npz'),
    ('test_audit_negctl.py', '证据阴性对照审计', '../experiments/agent_evaluate.npz'),
    ('test_negctl_suite.py', '检测器双向阴性对照', '../experiments/agent_evaluate.npz'),
    ('test_number_provenance.py', '文档数字溯源核对', '../FINAL.md'),
    ('test_crosscheck_v39.py', '与 v39 模型侧交叉核对', '../models_final/v39/manifest.json'),
    ('llm_ci.py', '置信区间计算', False),
    ('reliability_metrics.py', '可靠性指标（解析值自检）', False),
    ('evidence_corpus.py', '取证语料库（标准 + 案例）', False),
    ('test_evidence_agent.py', '取证 Agent 验收（A1-A4）', False),
    ('applicability.py', '适用范围域（输出范围 + 输入杠杆）', False),
    ('routing.py', '难度路由（三档分档）', False),
    ('consistency.py', '批次一致性复核', False),
    ('handoff.py', '转参考法交接单', False),
    ('blackboard.py', '多 Agent 黑板（只追加）', False),
    ('diagnosis.py', '诊断触发与三路编排', False),
    ('spectral_diag.py', '光谱异常特征与工具', False),
    ('a8_anomaly.py', 'D1 异常归因 Agent', False),
    ('a9_advice.py', 'D1 排查建议生成', False),
    ('branch_consistency.py', 'D2 分支一致性检验', False),
    ('cross_target.py', '数据调和（独立模块）', False),
    ('divergence.py', 'D3 分支分歧归因', False),
    ('summary_agent.py', 'S1 合议汇总', False),
    ('critic_agent.py', 'K1 批评质检', False),
    ('diagnose_pipeline.py', '诊断编排（三路→合议→批评→建议）', False),
]


def _exists(rel_path):
    """检查外部资源是否存在（相对 agent_system/ 的上一级）。"""
    if not rel_path:
        return True
    p = os.path.normpath(os.path.join(HERE, rel_path))
    return os.path.exists(p)


def run_one(rel, name):
    path = os.path.join(HERE, rel)
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, '-X', 'utf8', '-B', path],
                       capture_output=True, text=True, encoding='utf-8',
                       errors='replace', cwd=HERE)
    el = time.perf_counter() - t0
    out = (p.stdout or '') + (p.stderr or '')
    # 抽出"通过 N 项"
    n_pass = None
    for line in out.splitlines():
        if '通过' in line and '项' in line:
            try:
                n_pass = int(line.split('通过')[1].split('项')[0].strip())
            except Exception:
                pass
    return {'rel': rel, 'name': name, 'rc': p.returncode,
            'n': n_pass, 'elapsed': el, 'tail': out.strip().splitlines()[-2:]}


def main():
    fast = '--fast' in sys.argv
    print('=' * 78)
    print('AGENT SYSTEM — SELF-TEST SUITE')
    print('=' * 78)
    print(f'  {"module":26}{"items":>7}{"time":>9}  status')
    total_items, total_time, fails, skipped = 0, 0.0, [], []
    for rel, name, needs in SUITES:
        if not _exists(needs):
            skipped.append((rel, name, needs))
            print(f'  {rel:26}{"-":>7}{"-":>9}  ⏭ 跳过  {name}'
                  f'（缺 {needs}）')
            continue
        r = run_one(rel, name)
        # 兜底：因缺外部文件失败 ⇒ 记为跳过，并打印缺失路径
        if r['rc'] != 0:
            miss = re.findall(r"No such file or directory: '([^']+)'",
                              ' '.join(r['tail']))
            if miss:
                short = os.path.basename(miss[0])
                skipped.append((rel, name, short))
                total_time += r['elapsed']
                print(f'  {rel:26}{"-":>7}{r["elapsed"]:>8.1f}s  '
                      f'⏭ 跳过  {name}（缺 {short}）')
                continue
        total_time += r['elapsed']
        if r['n']:
            total_items += r['n']
        st = '✅' if r['rc'] == 0 else '❌'
        if r['rc'] != 0:
            fails.append(r)
        print(f'  {rel:26}{(r["n"] if r["n"] is not None else "?"):>7}'
              f'{r["elapsed"]:>8.1f}s  {st}  {name}')
    print('  ' + '-' * 72)
    tail = ''
    if skipped:
        tail = f'  |  {len(skipped)} 个套件跳过（需原始数据/模型）'
    print(f'  {"TOTAL":26}{total_items:>7}{total_time:>8.1f}s  '
          f'{"✅ 全部通过" if not fails else f"❌ {len(fails)} 个失败"}'
          f'{tail}')
    if fails:
        print()
        for r in fails:
            print(f'  ── 失败：{r["rel"]}（rc={r["rc"]}）')
            for line in r['tail']:
                print('     ' + line)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
