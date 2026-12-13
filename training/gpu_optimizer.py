"""Adam updates using DirectML-supported tensor operations."""

import math

import torch


class GpuAdam(torch.optim.Optimizer):
    """Adam without DirectML's unsupported lerp/foreach kernels."""

    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8):
        if lr <= 0 or eps < 0 or not all(0 <= beta < 1 for beta in betas):
            raise ValueError("invalid Adam hyperparameters")
        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps})

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("GpuAdam does not support closures")
        for group in self.param_groups:
            if (group.get("weight_decay", 0) != 0 or group.get("amsgrad", False) or
                    group.get("maximize", False) or group.get("differentiable", False) or
                    group.get("decoupled_weight_decay", False)):
                raise ValueError("unsupported Adam options in checkpoint")
            beta1, beta2 = group["betas"]
            lr, eps = group["lr"], group["eps"]
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.is_sparse:
                    raise ValueError("GpuAdam does not support sparse gradients")
                state = self.state[parameter]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(parameter)
                    state["exp_avg_sq"] = torch.zeros_like(parameter)
                step = state["step"]
                if torch.is_tensor(step):
                    if step.device.type != "cpu":
                        raise ValueError("Adam checkpoint step must be on CPU")
                    step = int(step.item())
                step += 1
                average = beta1 * state["exp_avg"] + (1 - beta1) * gradient
                square = beta2 * state["exp_avg_sq"] + (1 - beta2) * gradient.square()
                correction1 = 1 - beta1 ** step
                correction2 = 1 - beta2 ** step
                denominator = square.sqrt() / math.sqrt(correction2) + eps
                parameter.add_(-(lr / correction1) * average / denominator)
                state["step"], state["exp_avg"], state["exp_avg_sq"] = step, average, square
