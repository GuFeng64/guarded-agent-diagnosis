# -*- coding: utf-8 -*-
"""evidence_corpus.py — 取证 Agent 的两个语料库

## 依据
    AGENT_CHARTER.md 第 7 章：缺口 G-A（没有依据来源）、G-B（没有历史经验）
    角色①：取证 Agent（agentic RAG）

## 两个库
    StandardCorpus  —— 标准与规范条文。用于把"合规判定"从硬编码数升级为可引用的依据。
    CaseCorpus      —— 历史案例。用于给决策 Agent 一个"经验通道"。

## ⚠️ 两个硬约束
    1. **标准库不编造条款号**：只收录可确认的要求，条款号留待对照标准原文核对，
       条目标注 `verify` 字段说明需要核对什么。
    2. **案例库必须按折留出**：评估第 k 折时，案例库只含其余折的样本，
       否则检索到当前样本即构成标签泄漏（验收项 A2）。
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# ======================================================================
# 一、标准库
# ======================================================================

#: 条文条目。字段含义：
#:   id          唯一标识
#:   category    类别：national_standard / method_standard / project_rule /
#:               dataset / model_card / terminology / failure_mode
#:   standard    来源名称（用于报告引用）
#:   topic       涉及的目标成分或主题
#:   requirement 要求内容
#:   kind        limit_low / limit_range / method / definition / fact / procedure
#:   value       数值要求（若适用）
#:   confidence  verified（已验证）｜ needs_check（数值待对照原文）｜ project_defined（本项目设定）
#:   source      来源说明
#:   verify      需核对的内容
STANDARD_ENTRIES: List[Dict] = [
    # ==================== 国标条文 ====================
    {
        'id': 'GB19645-fat-limit',
        'category': 'national_standard',
        'standard': 'GB 19645-2010《食品安全国家标准 巴氏杀菌乳》',
        'topic': 'Fat',
        'requirement': '全脂巴氏杀菌乳的脂肪含量要求不低于 3.1 g/100g。',
        'kind': 'limit_low', 'value': 3.1,
        'confidence': 'needs_check',
        'source': 'GB 19645-2010',
        'verify': '条款编号与"全脂"适用范围需对照标准原文核对',
    },
    {
        'id': 'GB19645-prot-limit',
        'category': 'national_standard',
        'standard': 'GB 19645-2010《食品安全国家标准 巴氏杀菌乳》',
        'topic': 'Prot',
        'requirement': '巴氏杀菌乳的蛋白质含量要求不低于 2.9 g/100g。',
        'kind': 'limit_low', 'value': 2.9,
        'confidence': 'needs_check',
        'source': 'GB 19645-2010',
        'verify': '条款编号需对照标准原文核对',
    },
    {
        'id': 'GB19645-nfs-limit',
        'category': 'national_standard',
        'standard': 'GB 19645-2010《食品安全国家标准 巴氏杀菌乳》',
        'topic': 'TS',
        'requirement': '巴氏杀菌乳的非脂乳固体要求不低于 8.1 g/100g。',
        'kind': 'limit_low', 'value': 8.1,
        'confidence': 'needs_check',
        'source': 'GB 19645-2010',
        'verify': '数值与条款编号需对照标准原文核对',
    },
    {
        'id': 'GB19645-fat-partial',
        'category': 'national_standard',
        'standard': 'GB 19645-2010《食品安全国家标准 巴氏杀菌乳》',
        'topic': 'Fat',
        'requirement': '脱脂与部分脱脂产品的脂肪含量另有区间要求，与全脂产品不同。',
        'kind': 'limit_range', 'value': None,
        'confidence': 'needs_check',
        'source': 'GB 19645-2010',
        'verify': '脱脂/部分脱脂的具体区间数值需对照标准原文核对',
    },
    {
        'id': 'GB25190-fat-limit',
        'category': 'national_standard',
        'standard': 'GB 25190-2010《食品安全国家标准 灭菌乳》',
        'topic': 'Fat',
        'requirement': '全脂灭菌乳的脂肪含量要求不低于 3.1 g/100g。',
        'kind': 'limit_low', 'value': 3.1,
        'confidence': 'needs_check',
        'source': 'GB 25190-2010',
        'verify': '条款编号与"全脂"适用范围需对照标准原文核对',
    },
    {
        'id': 'GB25190-prot-limit',
        'category': 'national_standard',
        'standard': 'GB 25190-2010《食品安全国家标准 灭菌乳》',
        'topic': 'Prot',
        'requirement': '灭菌乳的蛋白质含量要求不低于 2.9 g/100g。',
        'kind': 'limit_low', 'value': 2.9,
        'confidence': 'needs_check',
        'source': 'GB 25190-2010',
        'verify': '条款编号需对照标准原文核对',
    },
    {
        'id': 'GB25190-nfs-limit',
        'category': 'national_standard',
        'standard': 'GB 25190-2010《食品安全国家标准 灭菌乳》',
        'topic': 'TS',
        'requirement': '灭菌乳的非脂乳固体要求不低于 8.1 g/100g。',
        'kind': 'limit_low', 'value': 8.1,
        'confidence': 'needs_check',
        'source': 'GB 25190-2010',
        'verify': '数值与条款编号需对照标准原文核对',
    },
    {
        'id': 'GB25190-only-milk',
        'category': 'national_standard',
        'standard': 'GB 25190-2010《食品安全国家标准 灭菌乳》',
        'topic': 'method',
        'requirement': '灭菌乳仅以生牛（羊）乳为原料，不添加其他成分；复原乳另按相关规定标示。',
        'kind': 'definition', 'value': None,
        'confidence': 'verified',
        'source': 'GB 25190-2010',
        'verify': '具体表述需对照标准原文核对',
    },

    # ==================== 方法标准 ====================
    {
        'id': 'ISO9622-method',
        'category': 'method_standard',
        'standard': 'ISO 9622（乳与乳制品 中红外光谱法测定）',
        'topic': 'method',
        'requirement': ('该标准规定乳与乳制品中脂肪、蛋白质、乳糖等成分的中红外光谱测定方法，'
                        '并给出方法的重复性与再现性要求。'),
        'kind': 'method', 'value': None,
        'confidence': 'verified',
        'source': 'ISO 9622',
        'verify': '具体精密度数值（重复性限、再现性限）需对照标准原文核对',
    },
    {
        'id': 'ref-method-gravimetric',
        'category': 'method_standard',
        'standard': '乳与乳制品成分测定的参考方法（化学法）',
        'topic': 'method',
        'requirement': ('脂肪常用罗兹-哥特里法或盖勃法测定，蛋白质常用凯氏定氮法测定；'
                        '这些化学法结果作为近红外/中红外快速方法的比对基准。'),
        'kind': 'method', 'value': None,
        'confidence': 'verified',
        'source': '乳品分析通用方法',
        'verify': '所引具体标准编号需按实际使用的标准核对',
    },
    {
        'id': 'fast-method-validation',
        'category': 'method_standard',
        'standard': '快速方法替代参考方法的一般要求',
        'topic': 'method',
        'requirement': ('近红外/中红外快速方法在替代化学参考方法前，需用足够样本量'
                        '与参考方法结果比对，且比对需覆盖目标成分的整个含量范围。'),
        'kind': 'method', 'value': None,
        'confidence': 'verified',
        'source': '分析方法验证的一般原则',
        'verify': '所需的样本量与统计判据需按适用标准核对',
    },
    {
        'id': 'spectral-preprocessing-convention',
        'category': 'method_standard',
        'standard': '近红外光谱预处理惯例',
        'topic': 'method',
        'requirement': ('散射校正常用标准正态变换（SNV）或多元散射校正（MSC）；'
                        '求导常用 Savitzky-Golay 卷积平滑后的一阶或二阶导数。'
                        '散射校正与求导的顺序会影响结果，需在报告中明确。'),
        'kind': 'method', 'value': None,
        'confidence': 'verified',
        'source': '化学计量学通用做法',
        'verify': '—',
    },

    # ==================== 本项目规则 ====================
    {
        'id': 'grade-pricing-def',
        'category': 'project_rule',
        'standard': '企业收购分级规则（本项目设定，非国标）',
        'topic': 'Fat',
        'requirement': '收购按成分分档计价：脂肪的分档阈值为 4.0 / 4.5 / 5.0 g/100g，跨越档位即产生价差损失。',
        'kind': 'definition', 'value': None,
        'confidence': 'project_defined',
        'source': '本项目设定',
        'verify': '实际企业规则需按合同核对',
    },
    {
        'id': 'grade-pricing-prot',
        'category': 'project_rule',
        'standard': '企业收购分级规则（本项目设定，非国标）',
        'topic': 'Prot',
        'requirement': '蛋白质的分档阈值为 3.4 / 3.7 / 4.0 g/100g。',
        'kind': 'definition', 'value': None,
        'confidence': 'project_defined',
        'source': '本项目设定',
        'verify': '实际企业规则需按合同核对',
    },
    {
        'id': 'grade-pricing-ts',
        'category': 'project_rule',
        'standard': '企业收购分级规则（本项目设定，非国标）',
        'topic': 'TS',
        'requirement': '总固形物的分档阈值为 13.5 / 14.5 / 15.5 g/100g。',
        'kind': 'definition', 'value': None,
        'confidence': 'project_defined',
        'source': '本项目设定',
        'verify': '实际企业规则需按合同核对',
    },
    {
        'id': 'reportability-rpd',
        'category': 'project_rule',
        'standard': '本项目可报告性规则（非国标）',
        'topic': 'method',
        'requirement': ('成分是否可报告由模型的相对分析误差（RPD）决定：'
                        '脂肪、蛋白质、总固形物达到可报告等级；乳糖与尿素未达到，只能转参考法。'),
        'kind': 'definition', 'value': None,
        'confidence': 'project_defined',
        'source': '本项目模型侧定稿文档',
        'verify': '分级阈值需与模型侧定稿文档一致',
    },
    {
        'id': 'action-cost-ratio',
        'category': 'project_rule',
        'standard': '本项目动作成本设定',
        'topic': 'method',
        'requirement': ('以「判错一档 = 1.0」为基准单位，一次复测的代价为 0.20，'
                        '一次化学参考法的代价为 0.60。即判错概率超过 0.20 时复测划算、'
                        '超过 0.60 时转参考法划算。'),
        'kind': 'definition', 'value': 0.20,
        'confidence': 'project_defined',
        'source': '本项目设定',
        'verify': '实际成本比例需按实验室计价核对',
    },
    {
        'id': 'conformal-coverage',
        'category': 'project_rule',
        'standard': '本项目区间构造方式',
        'topic': 'method',
        'requirement': ('预测区间用逐折交叉保形构造，名义覆盖率 90%，'
                        '实测覆盖率 90.3%。半宽为常数，所有样本共用同一半宽。'),
        'kind': 'procedure', 'value': 0.90,
        'confidence': 'verified',
        'source': '本项目实测',
        'verify': '—',
    },
    {
        'id': 'degradation-tiers',
        'category': 'project_rule',
        'standard': '本项目退化处置规则',
        'topic': 'method',
        'requirement': ('按缺失分支对融合效果的影响分四档：无缺失为正常；影响很小的为可接受但需声明；'
                        '影响中等的建议重跑；整族缺失（三个 TabPFN 变体全缺，影响 0.0258）直接终止并拒绝出报告。'),
        'kind': 'procedure', 'value': 0.0258,
        'confidence': 'verified',
        'source': '本项目实测',
        'verify': '—',
    },
    {
        'id': 'budget-rule',
        'category': 'project_rule',
        'standard': '本项目批量预算规则',
        'topic': 'method',
        'requirement': ('逐样本判定可复测后，整批复测数不得超过预算比例乘以批大小；'
                        '超出时按期望损失从高到低保留，其余回退为报告。'),
        'kind': 'procedure', 'value': None,
        'confidence': 'verified',
        'source': '本项目实测',
        'verify': '—',
    },

    # ==================== 数据集 ====================
    {
        'id': 'ds-mems',
        'category': 'dataset',
        'standard': 'MEMS 便携近红外数据集（本项目主数据集）',
        'topic': 'method',
        'requirement': ('该数据集来自 Valio 的便携传感器采集，共 297 条样本、71 头牛（每头最多 6 次采样），'
                        '五个成分标签为脂肪、蛋白质、乳糖、总固形物、尿素；'
                        '四条原始光谱通道分别覆盖约 1100–1350、1550–1950、1550–1950、2000–2450 纳米。'),
        'kind': 'fact', 'value': None,
        'confidence': 'verified',
        'source': 'Zenodo 5525748（CC-BY-4.0）',
        'verify': '—',
    },
    {
        'id': 'ds-kuleuven',
        'category': 'dataset',
        'standard': 'KU Leuven 近红外数据集',
        'topic': 'method',
        'requirement': ('该数据集共 1,224 条光谱、256 个波长点（960–1690 纳米）、41 头牛，'
                        '标签为脂肪、蛋白质、乳糖；数据来自实验室级傅里叶变换光谱仪。'),
        'kind': 'fact', 'value': None,
        'confidence': 'verified',
        'source': 'Zenodo 8263430',
        'verify': '—',
    },
    {
        'id': 'ds-guerra',
        'category': 'dataset',
        'standard': 'Guerra 双仪器近红外数据集',
        'topic': 'method',
        'requirement': ('该数据集共 333 个样品，每个样品用两台不同仪器各测一次（合计 666 条记录），'
                        '331 个波长点（740–1070 纳米），标签为脂肪、蛋白质、酪蛋白、尿素。'),
        'kind': 'fact', 'value': None,
        'confidence': 'verified',
        'source': 'Dataverse 10.34810/data1963',
        'verify': '—',
    },
    {
        'id': 'ds-label-noise',
        'category': 'dataset',
        'standard': '标签噪声上限（由参考方法精密度推出）',
        'topic': 'method',
        'requirement': ('按参考方法精密度推算的可解释方差上限：脂肪约 0.998、蛋白质约 0.992、'
                        '乳糖约 0.930。超过该上限的提升空间来自标签噪声而非模型能力。'),
        'kind': 'fact', 'value': 0.998,
        'confidence': 'verified',
        'source': '本项目按 ISO 9622 精密度推算',
        'verify': '—',
    },
    {
        'id': 'ds-sample-unit',
        'category': 'dataset',
        'standard': '交叉验证的分组单位',
        'topic': 'method',
        'requirement': ('同一头牛的多次采样之间存在相关性，因此交叉验证必须按牛分组，'
                        '不能按样本随机划分，否则会高估泛化能力。'),
        'kind': 'procedure', 'value': None,
        'confidence': 'verified',
        'source': '本项目实测（分组与不分组差异显著）',
        'verify': '—',
    },

    # ==================== 模型卡 ====================
    {
        'id': 'model-b1',
        'category': 'model_card',
        'standard': '分支 b1：水包络注意力网络',
        'topic': 'method',
        'requirement': ('该分支用波段形状描述子作为输入，经水包络建模与目标条件注意力输出，'
                        '参数量约 5.8 万；在主数据集上蛋白质与总固形物表现较好。'),
        'kind': 'fact', 'value': 57617,
        'confidence': 'verified',
        'source': '本项目模型侧定稿文档',
        'verify': '—',
    },
    {
        'id': 'model-cnn',
        'category': 'model_card',
        'standard': '分支 CNN：尺度膨胀一维卷积网络',
        'topic': 'method',
        'requirement': ('该分支用多尺度膨胀卷积核在波长轴上做卷积，能利用相邻波长的局部形态；'
                        '在脂肪上表现较好，在蛋白质与乳糖上弱于其他分支。'),
        'kind': 'fact', 'value': None,
        'confidence': 'verified',
        'source': '本项目模型侧定稿文档',
        'verify': '—',
    },
    {
        'id': 'model-tabpfn',
        'category': 'model_card',
        'standard': '分支 TabPFN：零训练参数的上下文学习变体',
        'topic': 'method',
        'requirement': ('三个变体（不同特征构造与上下文规模）均无可训练参数，'
                        '靠预训练模型的上下文推断给出预测；小样本场景下表现稳定，是融合的主干。'),
        'kind': 'fact', 'value': None,
        'confidence': 'verified',
        'source': '本项目模型侧定稿文档',
        'verify': '—',
    },
    {
        'id': 'model-fusion',
        'category': 'model_card',
        'standard': '五分支融合方式',
        'topic': 'method',
        'requirement': ('融合分三层：分支级等权平均；逐成分仿射校准修正尺度与偏移；'
                        '总固形物再做结构性闭合（与脂肪加蛋白加乳糖加灰分的组合按权重混合）。'
                        '融合层的自由度合计约 60 个标量。'),
        'kind': 'procedure', 'value': None,
        'confidence': 'verified',
        'source': '本项目模型侧定稿文档',
        'verify': '—',
    },
    {
        'id': 'model-weakness-lact',
        'category': 'model_card',
        'standard': '模型已知弱点：乳糖与尿素',
        'topic': 'Lact',
        'requirement': ('乳糖与尿素的预测精度不足以上报：乳糖的相对分析误差约 1.6，'
                        '尿素的决定系数仅约 0.13。对这两个成分，无论复测多少次结果都一样，'
                        '正确处置是转化学参考法。'),
        'kind': 'fact', 'value': 0.13,
        'confidence': 'verified',
        'source': '本项目模型侧定稿文档',
        'verify': '—',
    },
    {
        'id': 'model-sigma-role',
        'category': 'model_card',
        'standard': '不确定性信号 σ 的适用范围',
        'topic': 'method',
        'requirement': ('σ 为五分支预测分歧的标准差，与绝对误差的相关系数约 0.08–0.29。'
                        '该强度足以用于样本排序，但不足以用来调节区间宽度。'),
        'kind': 'fact', 'value': 0.29,
        'confidence': 'verified',
        'source': '本项目实测',
        'verify': '—',
    },

    # ==================== 术语 ====================
    {
        'id': 'term-rpd',
        'category': 'terminology',
        'standard': '相对分析误差（RPD）',
        'topic': 'method',
        'requirement': 'RPD 等于验证集真值的标准差除以预测的均方根误差，衡量模型相对"直接猜均值"的改善倍数。',
        'kind': 'definition', 'value': None,
        'confidence': 'verified',
        'source': '化学计量学通用定义',
        'verify': '—',
    },
    {
        'id': 'term-r2',
        'category': 'terminology',
        'standard': '决定系数（R²）',
        'topic': 'method',
        'requirement': 'R² 等于 1 减去残差平方和与总平方和之比，取值越大表示解释的方差比例越高。',
        'kind': 'definition', 'value': None,
        'confidence': 'verified',
        'source': '统计学通用定义',
        'verify': '—',
    },
    {
        'id': 'term-conformal',
        'category': 'terminology',
        'standard': '保形预测（conformal prediction）',
        'topic': 'method',
        'requirement': ('保形预测用校准集上的残差分位数构造预测区间，只要求样本可交换，'
                        '不要求残差服从特定分布，因而覆盖率有有限样本保证。'),
        'kind': 'definition', 'value': None,
        'confidence': 'verified',
        'source': '保形预测方法文献',
        'verify': '—',
    },
    {
        'id': 'term-aurc',
        'category': 'terminology',
        'standard': '风险-覆盖曲线下面积（AURC）',
        'topic': 'method',
        'requirement': ('AURC 把样本按可疑度排序，逐点计算"拒绝前若干比例样本后的剩余风险"，'
                        '再对覆盖比例积分；值越小表示排序越能把错误样本排到前面。'),
        'kind': 'definition', 'value': None,
        'confidence': 'verified',
        'source': '选择性预测文献',
        'verify': '—',
    },
    {
        'id': 'term-nfs',
        'category': 'terminology',
        'standard': '非脂乳固体（NFS）',
        'topic': 'TS',
        'requirement': '非脂乳固体指总固形物中扣除脂肪后的部分，主要包括蛋白质、乳糖与矿物质。',
        'kind': 'definition', 'value': None,
        'confidence': 'verified',
        'source': '乳品化学通用定义',
        'verify': '—',
    },

    # ==================== 失效模式 ====================
    {
        'id': 'fail-spike',
        'category': 'failure_mode',
        'standard': '失效模式：光谱尖峰',
        'topic': 'method',
        'requirement': ('尖峰表现为个别波长点相对平滑参考的突变。判定指标为"最大偏离除以原始信号标准差"，'
                        '干净光谱约 0.07、注入尖峰后 2.3–2.6、修复后 0.28–0.50。'
                        '修复需迭代进行，因为相邻尖峰会互相掩护。'),
        'kind': 'procedure', 'value': 2.3,
        'confidence': 'verified',
        'source': '本项目实测',
        'verify': '—',
    },
    {
        'id': 'fail-missing-branch',
        'category': 'failure_mode',
        'standard': '失效模式：模型分支缺失',
        'topic': 'method',
        'requirement': ('分支缺失的常见原因包括模型文件缺失或损坏、显存不足、推理服务不可用、推理超时。'
                        '系统按缺失影响分档处置，整族缺失时拒绝出报告。'),
        'kind': 'procedure', 'value': None,
        'confidence': 'verified',
        'source': '本项目设计',
        'verify': '—',
    },
    {
        'id': 'fail-confident-wrong',
        'category': 'failure_mode',
        'standard': '失效模式：自信地错',
        'topic': 'method',
        'requirement': ('存在一类样本，分支间分歧很小但实际误差很大。对这类样本，'
                        '按不确定性收窄区间会使其覆盖率显著低于名义值，因此区间宽度不应随不确定性缩放。'),
        'kind': 'fact', 'value': 0.57,
        'confidence': 'verified',
        'source': '本项目实测',
        'verify': '—',
    },
    {
        'id': 'fail-batch-inconsistency',
        'category': 'failure_mode',
        'standard': '失效模式：批次内处置不一致',
        'topic': 'method',
        'requirement': ('逐样本独立决策时，批次内近似相同的样本可能得到不同处置，'
                        '这在实验室审计中被视为缺陷；应做事后一致性复核。'),
        'kind': 'procedure', 'value': None,
        'confidence': 'verified',
        'source': '本项目设计',
        'verify': '—',
    },
]

#: 检索时忽略的停用词
_STOP = set('的 了 是 在 和 与 或 及 对 为 不 有 中 上 下 也 就 都 而 这 那 一个 我们'.split())


def _tokens(text: str) -> List[str]:
    """极简分词：英文/数字按词，中文按二元切片。不引入额外依赖。"""
    text = str(text).lower()
    out: List[str] = []
    for w in re.findall(r'[a-z0-9][a-z0-9._%-]*', text):
        if w not in _STOP:
            out.append(w)
    for run in re.findall(r'[\u4e00-\u9fff]+', text):
        if len(run) == 1:
            out.append(run)
        else:
            out.extend(run[i:i + 2] for i in range(len(run) - 1))
    return out


class StandardCorpus:
    """标准与规范条文库（只读检索）。"""

    def __init__(self, entries: Optional[Sequence[Dict]] = None):
        self.entries = list(entries if entries is not None else STANDARD_ENTRIES)
        self._toks = [_tokens(' '.join(str(e.get(k, '')) for k in
                                      ('standard', 'topic', 'requirement')))
                      for e in self.entries]

    # ---------- 检索 ----------
    def search(self, query: str, k: int = 3,
               topic: Optional[str] = None) -> List[Dict]:
        """按词重叠打分检索。返回按分数降序的前 k 条（分数为 0 的不返回）。

        刻意保持可解释：分数就是查询词在条目中出现的种类数。
        """
        qt = set(_tokens(query))
        if topic:
            qt.add(str(topic).lower())
        scored: List[Tuple[int, int]] = []
        for i, toks in enumerate(self._toks):
            if topic and self.entries[i].get('topic') not in (topic, 'method'):
                continue
            s = len(qt & set(toks))
            if s > 0:
                scored.append((s, i))
        scored.sort(key=lambda x: (-x[0], x[1]))
        out = []
        for s, i in scored[:k]:
            e = dict(self.entries[i])
            e['score'] = s
            out.append(e)
        return out

    def get(self, entry_id: str) -> Optional[Dict]:
        for e in self.entries:
            if e['id'] == entry_id:
                return dict(e)
        return None

    def resolve_citation(self, entry_id: str) -> Optional[str]:
        """把条目 id 解析成可写进报告的引用字符串（验收项 A3）。"""
        e = self.get(entry_id)
        if e is None:
            return None
        return f"{e['standard']}：{e['requirement']}"


# ======================================================================
# 二、案例库
# ======================================================================

class CaseCorpus:
    """历史决策案例库。

    ## 硬约束（验收项 A2）
        必须按折留出：评估第 k 折时，库中只能有其余折的样本。
        构造时传入 `exclude_fold`，或事后调用 `for_fold(k)` 取子集。

    ## 案例记录
        case_id   样本标识
        fold      所属折
        target    成分
        yhat      当时的预测值
        half_width 当时的区间半宽
        thr_dist  预测值到最近分级阈值的距离（无阈值则为 None）
        action    当时的处置（report / retest / reference）
        ref_value 事后用参考法测得的真实值
        grade_ok  若按预测值定档、按真实值定档，两者是否同档
    """

    def __init__(self, cases: Optional[Sequence[Dict]] = None):
        self.cases = list(cases or [])

    # ---------- 构造 ----------
    @classmethod
    def build(cls, Y: np.ndarray, yhat: np.ndarray, q: np.ndarray,
              targets: Sequence[str], folds: Sequence[Tuple],
              grade_thr: Optional[Dict[str, Tuple]] = None,
              reportable: Sequence[str] = ('Fat', 'Prot', 'TS'),
              decisions: Optional[Sequence[str]] = None,
              dataset: str = 'MEMS') -> 'CaseCorpus':
        """从模型产物构造案例库。

        Y        (n, nt) 真实值
        yhat     (n, nt) 折外预测
        q        (nt,)   保形半宽
        folds    GroupKFold 的分折
        decisions 每个样本的处置（缺省时按可报告性推导）
        """
        grade_thr = dict(grade_thr or {})
        n, nt = Y.shape
        cases: List[Dict] = []
        fold_of = np.full(n, -1, dtype=int)
        for fi, (_, te) in enumerate(folds):
            fold_of[te] = fi
        act_of = list(decisions) if decisions is not None else \
            ['report' if targets[ti] in reportable else 'reference'
             for ti in range(nt)]

        for i in range(n):
            for ti, t in enumerate(targets):
                thr = grade_thr.get(t) or ()
                yh = float(yhat[i, ti])
                yr = float(Y[i, ti])
                dist = (min(abs(yh - np.asarray(thr, dtype=float)))
                        if len(thr) else None)
                if len(thr):
                    g_hat = int(np.searchsorted(thr, yh))
                    g_ref = int(np.searchsorted(thr, yr))
                    ok = bool(g_hat == g_ref)
                else:
                    ok = None
                a = act_of[i] if len(act_of) == n else 'report'
                cases.append({
                    'case_id': f'{dataset}:S{i:03d}',
                    'dataset': dataset,
                    'fold': int(fold_of[i]),
                    'target': t,
                    'yhat': round(yh, 4),
                    'half_width': round(float(q[ti]), 4),
                    'thr_dist': (None if dist is None else round(float(dist), 4)),
                    'action': a,
                    'ref_value': round(yr, 4),
                    'grade_ok': ok,
                })
        return cls(cases)

    # ---------- 留出 ----------
    def for_fold(self, k: int) -> 'CaseCorpus':
        """返回**排除第 k 折**的案例库（评估第 k 折时使用）。"""
        return CaseCorpus([c for c in self.cases if c['fold'] != k])

    def assert_no_leak(self, fold_k: int, returned: Sequence[Dict]) -> None:
        """断言检索结果不含第 k 折的样本（验收项 A2）。"""
        bad = [c['case_id'] for c in returned if c['fold'] == fold_k]
        if bad:
            raise AssertionError(f'案例检索泄漏第 {fold_k} 折样本：{bad[:5]}')

    # ---------- 检索 ----------
    def search_similar(self, target: str, yhat: float,
                       half_width: Optional[float] = None,
                       k: int = 3,
                       exclude_fold: Optional[int] = None,
                       dataset: Optional[str] = None) -> List[Dict]:
        """按"同一成分 + 预测值接近 + 区间宽度接近"检索相似历史案例。

        `exclude_fold`：**在排序之前**排除该折的样本（结构性留出保证）。
        `dataset`：按数据集过滤。跨数据集的"经验"不可互换，混检无意义。
        相似度 = 1 / (1 + |Δ预测|/半宽 + 0.5·|Δ半宽|/半宽)，可解释且无需训练。
        """
        pool = [c for c in self.cases if c['target'] == target]
        if dataset is not None:
            pool = [c for c in pool if c.get('dataset') == dataset]
        if exclude_fold is not None:
            # ⭐ 必须在此处过滤：事后断言无法保证 top-k 一定覆盖到被排除折
            pool = [c for c in pool if c['fold'] != int(exclude_fold)]
        if not pool:
            return []
        hw = float(half_width if half_width is not None else pool[0]['half_width'])
        hw = max(hw, 1e-9)
        scored = []
        for c in pool:
            d_y = abs(float(c['yhat']) - float(yhat)) / hw
            d_w = abs(float(c['half_width']) - hw) / hw
            sim = 1.0 / (1.0 + d_y + 0.5 * d_w)
            scored.append((sim, c))
        scored.sort(key=lambda x: -x[0])
        out = []
        for sim, c in scored[:k]:
            r = dict(c)
            r['similarity'] = round(float(sim), 4)
            out.append(r)
        return out

    def merge(self, other: 'CaseCorpus') -> 'CaseCorpus':
        """把另一个库并入（用于合并多个数据集）。"""
        return CaseCorpus(self.cases + other.cases)

    def datasets(self) -> List[str]:
        return sorted({c.get('dataset', '?') for c in self.cases})

    def summary(self) -> Dict:
        """库的规模与构成，用于报告与审计。"""
        by_t: Dict[str, int] = {}
        by_a: Dict[str, int] = {}
        by_d: Dict[str, int] = {}
        for c in self.cases:
            by_t[c['target']] = by_t.get(c['target'], 0) + 1
            by_a[c['action']] = by_a.get(c['action'], 0) + 1
            d = c.get('dataset', '?')
            by_d[d] = by_d.get(d, 0) + 1
        return {'n_cases': len(self.cases), 'by_target': by_t,
                'by_action': by_a, 'by_dataset': by_d}


# ======================================================================
# 三、自测
# ======================================================================

def _self_test() -> int:
    ok, fail = 0, []

    def chk(name, cond):
        nonlocal ok
        if cond:
            ok += 1
        else:
            fail.append(name)

    # ---------- 标准库 ----------
    SC = StandardCorpus()
    r = SC.search('脂肪 限值 3.1', topic='Fat', k=5)
    chk('标准检索：能找到脂肪限值', any('GB' in x['standard'] for x in r))
    chk('标准检索：带分数', all('score' in x for x in r))
    chk('标准检索：topic 过滤生效',
        all(x['topic'] in ('Fat', 'method') for x in r))
    chk('标准检索：无关查询返回空', SC.search('完全无关的词组xyz') == [])

    # 引用解析（验收 A3）
    eid = STANDARD_ENTRIES[0]['id']
    cit = SC.resolve_citation(eid)
    chk('引用可解析', cit is not None and 'GB' in cit)
    chk('未知 id 返回 None', SC.resolve_citation('nope') is None)

    # 不编造条款号
    bad = [e['id'] for e in STANDARD_ENTRIES
           if re.search(r'第\s*\d+(\.\d+)*\s*条', e['requirement'])]
    chk('标准库不含编造条款号', bad == [])
    chk('每条都有 verify 字段', all('verify' in e and e['verify']
                                  for e in STANDARD_ENTRIES))

    # ---------- 案例库 ----------
    rng = np.random.default_rng(0)
    n, nt = 60, 3
    TGT = ['Fat', 'Prot', 'TS']
    Y = rng.normal(4.0, 0.5, (n, nt))
    yhat = Y + rng.normal(0, 0.2, (n, nt))
    q = np.array([0.3, 0.1, 0.35])
    folds = []
    idx = np.arange(n)
    for fi in range(5):
        te = idx[fi::5]
        tr = np.setdiff1d(idx, te)
        folds.append((tr, te))
    thr = {'Fat': (4.0, 4.5, 5.0), 'Prot': (3.4, 3.7, 4.0)}

    CC = CaseCorpus.build(Y, yhat, q, TGT, folds, grade_thr=thr)
    chk('案例库：规模 = n×nt', CC.summary()['n_cases'] == n * nt)
    chk('案例库：折标号齐全',
        sorted({c['fold'] for c in CC.cases}) == [0, 1, 2, 3, 4])

    # 留出（验收 A2）
    sub = CC.for_fold(2)
    chk('留出：第 2 折被排除',
        all(c['fold'] != 2 for c in sub.cases))
    chk('留出：其他折保留',
        len(sub.cases) == (n - len(folds[2][1])) * nt)

    sim = CC.search_similar('Fat', 4.1, q[0], k=3)
    chk('相似检索：返回 3 条', len(sim) == 3)
    chk('相似检索：同成分', all(c['target'] == 'Fat' for c in sim))
    chk('相似检索：相似度降序',
        all(sim[i]['similarity'] >= sim[i + 1]['similarity']
            for i in range(len(sim) - 1)))
    chk('相似检索：带真实值与结果',
        all('ref_value' in c and 'grade_ok' in c for c in sim))

    # 泄漏断言
    leaked = [c for c in CC.cases if c['fold'] == 2]
    try:
        CC.assert_no_leak(2, leaked)
        chk('泄漏断言：能检出泄漏', False)
    except AssertionError:
        chk('泄漏断言：能检出泄漏', True)
    CC.assert_no_leak(2, sub.cases)
    chk('泄漏断言：干净结果不误报', True)

    # 无阈值目标
    sub2 = CaseCorpus([c for c in CC.cases if c['target'] == 'TS'])
    chk('无阈值目标：thr_dist 为 None',
        all(c['thr_dist'] is None for c in sub2.cases))
    chk('无阈值目标：grade_ok 为 None',
        all(c['grade_ok'] is None for c in sub2.cases))

    # ---------- 汇总 ----------
    print('=' * 72)
    print('evidence_corpus.py 自测')
    print('=' * 72)
    print(f'  通过 {ok} 项 ｜ 失败 {len(fail)}')
    for f in fail:
        print(f'    ❌ {f}')
    if not fail:
        print(f'  标准库 {len(STANDARD_ENTRIES)} 条 ｜ 案例库自测 {n * nt} 条')
    return 0 if not fail else 1


if __name__ == '__main__':
    raise SystemExit(_self_test())
