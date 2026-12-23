"""2026-12 代码审查修复批次的回归测试：GradScaler 非有限步恢复。

训练循环在非有限步只调用了 ``scaler.unscale_()`` 就跳过 step/update：
loss scale 永不下调，且下一步的 ``unscale_()`` 抛 "unscale_() has already
been called on this optimizer since the last update()"，训练在第二个非
有限步直接崩溃。
"""

from __future__ import annotations


import math
import unittest

import torch

from _core_support import *
from exp._helpers import skip_step_with_scaler


class ReviewFixScalerTests(unittest.TestCase):
    maxDiff = None

    def test_skip_step_with_scaler_recovers(self):
        weight = torch.nn.Parameter(torch.tensor([1.0]))
        optimizer = torch.optim.SGD([weight], lr=0.1)
        scaler = torch.amp.GradScaler("cpu")
        scale_before = float(scaler.get_scale())
        weight_before = float(weight.detach())
        with torch.autocast("cpu", dtype=torch.float16):
            # fp16 下溢出的激活：反向得到非有限梯度。
            loss = torch.nn.functional.linear(
                weight.reshape(1, 1),
                torch.ones(1, 1) * 30000.0,
            ).sum()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_([weight], 1.0))
        self.assertFalse(math.isfinite(grad_norm))
        skip_step_with_scaler(scaler)
        # 检测到 inf：loss scale 被下调。
        self.assertLess(float(scaler.get_scale()), scale_before)
        # 非有限步没有更新参数。
        self.assertEqual(float(weight.detach()), weight_before)
        # 阶段已复位：下一步的 unscale_() 不再抛
        # "unscale_() has already been called on this optimizer since the
        # last update()"。
        optimizer.zero_grad(set_to_none=True)
        second = (weight * 1.0).sum()
        scaler.scale(second).backward()
        scaler.unscale_(optimizer)
        scaler.step(optimizer)
        scaler.update()
        # 恢复后的这一步是正常的有限步：参数被更新。
        self.assertNotEqual(float(weight.detach()), weight_before)
        # 未启用混合精度时是空操作。
        skip_step_with_scaler(None)
