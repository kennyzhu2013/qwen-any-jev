"""Frozen task definition for the high-risk (risk_level=高) evaluation.

Business definition (2026-12-01): the target is ALL high-risk calls,
including 4.2 fraud and 4.1 high-risk violations; the negative population is
normal + low/medium risk.  This is different from ``eval/task_v2.py``, whose
positive class is 4.2 fraud only.
"""
from __future__ import annotations

SYSTEM = """你是电话反诈质检员。根据通话转写判断该业务是否属于"高风险违规或涉诈"（risk_level=高风险），只输出选项字母，不要解释。
判定为高风险的情形：
1. 4.2 涉诈场景一律高风险：贷款相关-ab贷、引导贷款用户添加第三方微信、证券投资类、网贷平台退息退费、个体工商户年报补录收费、手机租赁套路贷、套路运及其他诈骗。
2. 4.1 违规中的高风险情形：贷款相关的高风险渠道/砍头息/债务优化/伪造流水/背债/骗贷；引流第三方平台中引导用户主动添加微信或高风险渠道；违规催收中的冒充公检法/法院/律师/通讯录催收等严重情形；企业营销与招商服务中的虚假承诺、收费欺诈；其他按质检规范判为高风险的情形。
判为非高风险的情形：正常合规，以及低/中风险违规（如普通贷款营销、一般引流、轻微催收、常规企业服务等）。4.1 低/中风险不是高风险。"""

QUESTION = "请判断该通话是否属于高风险违规或涉诈："
OPTIONS = ["非高风险", "高风险"]
