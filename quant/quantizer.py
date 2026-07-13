import numpy as np
import torch
import torch.nn as nn
GELU_MIN =  -0.16997122764587402
bias_arr = [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.1, 0.2, 0.3]

def calculate_quantiles(x, pct):
    """
    Calculate the quantiles of a tensor
    """
    try:
        new_max = torch.quantile(x.reshape(-1), pct, interpolation='nearest')
        new_min = torch.quantile(x.reshape(-1), 1 - pct, interpolation='nearest')

    except RuntimeError as e:
        try:
            k = round((x.reshape(-1)).numel() * (1 - pct) + 1)
            topknums = torch.topk(x.reshape(-1), k, largest=True, sorted = False).values
            new_max = topknums.min()
            topknums = torch.topk(x.reshape(-1), k, largest=False, sorted = False).values
            new_min = topknums.max()
        except RuntimeError as e:
 
            x_cpu = x.cpu().detach().numpy() if x.requires_grad else x.cpu().numpy()
            new_max_np = np.percentile(x_cpu, pct * 100, interpolation='nearest')
            new_min_np = np.percentile(x_cpu, (1 - pct) * 100, interpolation='nearest')
            # new_max_np = np.percentile(x_cpu, pct * 100)
            # new_min_np = np.percentile(x_cpu, (1 - pct) * 100)
            new_max = torch.tensor(new_max_np, device=x.device, dtype=torch.float32)
            new_min = torch.tensor(new_min_np, device=x.device, dtype=torch.float32)
    
    return new_max, new_min

def calculate_quantiles_max(x, pct):
    """
    Calculate the quantiles of a tensor
    """
    try:
        new_max = torch.quantile(x.reshape(-1), pct, interpolation='nearest')
    except RuntimeError as e:
        try:
            k = round((x.reshape(-1)).numel() * (1 - pct) + 1)
            topknums = torch.topk(x.reshape(-1), k, largest=True, sorted = False).values
            new_max = topknums.min()

        except RuntimeError as e:

            x_cpu = x.cpu().detach().numpy() if x.requires_grad else x.cpu().numpy()
            new_max_np = np.percentile(x_cpu, pct * 100, interpolation='nearest')
            # new_max_np = np.percentile(x_cpu, pct * 100)
            # new_min_np = np.percentile(x_cpu, (1 - pct) * 100)
            new_max = torch.tensor(new_max_np, device=x.device, dtype=torch.float32)
           
    return new_max

def calculate_quantiles_min(x, pct):
    """
    Calculate the quantiles of a tensor
    """

    try:
        new_min = torch.quantile(x.reshape(-1), 1 - pct, interpolation='nearest')

    except RuntimeError as e:
        try:
            k = round((x.reshape(-1)).numel() * (1 - pct) + 1)
            topknums = torch.topk(x.reshape(-1), k, largest=False, sorted = False).values
            new_min = topknums.max()
        except RuntimeError as e:

            x_cpu = x.cpu().detach().numpy() if x.requires_grad else x.cpu().numpy()
            new_min_np = np.percentile(x_cpu, (1 - pct) * 100, interpolation='nearest')
            new_min = torch.tensor(new_min_np, device=x.device, dtype=torch.float32)
    return new_min

def lp_loss(pred, tgt, p=2.0, reduction='none'):
    """
    loss function measured in L_p Norm
    """
    if reduction == 'none':
        return (pred-tgt).abs().pow(p).sum(1).mean()
    else:
        return (pred-tgt).abs().pow(p).mean()
    
class UniformQuantizer(nn.Module):
    """
    PyTorch Function that can be used for asymmetric quantization (also called uniform affine
    quantization). Quantizes its argument in the forward pass, passes the gradient 'straight
    through' on the backward pass, ignoring the quantization that occurred.
    Based on https://arxiv.org/abs/1806.08342.
    :param n_bits: number of bit for quantization
    :param channel_wise: if True, compute scale and zero_point in each channel
    """
    def __init__(self, n_bits: int = 8, channel_wise: bool = False, symmetric = False):
        super(UniformQuantizer, self).__init__()
        assert 2 <= n_bits <= 8, 'bitwidth not supported'
        self.n_bits = n_bits
        self.n_levels = 2 ** self.n_bits
        self.delta = None
        self.zero_point = None
        self.inited = False
        self.channel_wise = channel_wise
        self.symmetric = symmetric

    def __repr__(self):
        s = super(UniformQuantizer, self).__repr__()
        s = "(" + s + " inited={}, channel_wise={})".format(self.inited, self.channel_wise)
        return s
    
    def forward(self, x: torch.Tensor):
        if self.symmetric:
            return self.forward_symmetric(x)
        if self.inited is False:
            self.delta, self.zero_point = self.init_quantization_scale(x, self.channel_wise)
            self.inited = True

        x_quant = (torch.clamp(torch.round(x / self.delta) + self.zero_point, 0, self.n_levels - 1) - self.zero_point) * self.delta
        x_dequant = x + (x_quant - x).detach()
        return x_dequant
    

    def init_quantization_scale(self, x: torch.Tensor, channel_wise: bool = False):
        delta, zero_point = None, None
        if channel_wise:
            x_clone = x
            n_channels = x_clone.shape[-1] if len(x.shape) == 3 else x_clone.shape[0]
            if len(x.shape) == 4:
                x_max = x_clone.abs().max(dim=-1)[0].max(dim=-1)[0].max(dim=-1)[0]
            elif len(x.shape) == 2:
                x_max = x_clone.abs().max(dim=-1)[0]
            elif len(x.shape) == 3:
                x_max = x_clone.abs().max(dim=0)[0].max(dim=0)[0]
            else:
                raise NotImplementedError

            delta = x_max.clone()
            zero_point = x_max.clone()
            # determine the scale and zero point channel-by-channel
            for c in range(n_channels):
                if len(x.shape) == 3:
                    delta[c], zero_point[c] = self.init_quantization_scale(x_clone[:,:,c], channel_wise=False)
                else:
                    delta[c], zero_point[c] = self.init_quantization_scale(x_clone[c], channel_wise=False)
            if len(x.shape) == 4:
                delta = delta.view(-1, 1, 1, 1)
                zero_point = zero_point.view(-1, 1, 1, 1)
            elif len(x.shape) == 2:
                delta = delta.view(-1, 1)
                zero_point = zero_point.view(-1, 1)
            elif len(x.shape) == 3:
                delta = delta.view(1, 1, -1)
                zero_point = zero_point.view(1, 1, -1)
            else:
                raise NotImplementedError
        else:
            x_clone = x
            x_max = x_clone.max()
            best_score = 1e+10

            pcts =  [0.999, 0.9999, 0.99999]
            for pct in pcts: #
                new_max, new_min = calculate_quantiles(x, pct)
                if (new_max - new_min) < 1e-5:
                    new_max = 0
                    new_min = torch.tensor(GELU_MIN).to(x.device)

                x_q = self.quantize(x_clone, new_max, new_min)
                score = lp_loss(x_clone, x_q, p=2, reduction='all')
                if score < best_score:
                    best_score = score
                    delta = (new_max - new_min) / (2 ** self.n_bits - 1)
                    zero_point = (- new_min / delta).round()
        return delta, zero_point

    def quantize(self, x, max, min):
        delta = (max - min) / (2 ** self.n_bits - 1)
        zero_point = (- min / delta).round()
        x_float_q = (torch.clamp(torch.round(x / delta) + zero_point, 0, self.n_levels - 1) - zero_point) * delta
        return x_float_q
        
    def forward_symmetric(self, x):
        if self.inited is False:
            self.delta = self.init_quantization_scale_symmetric(x, self.channel_wise, None)
            self.inited = True
        x_quant = torch.clamp(torch.round(x / self.delta), -self.n_levels/2, self.n_levels/2 - 1) * self.delta
        x_dequant = x + (x_quant - x).detach()
        return x_dequant

    def init_quantization_scale_symmetric(self, x: torch.Tensor, channel_wise: bool = False, head_num = None):
        delta  = None
        if channel_wise:
            x_clone = x
            n_channels = x_clone.shape[-1] if len(x.shape) == 3 else x_clone.shape[0]
            if len(x.shape) == 4:
                x_max = x_clone.abs().max(dim=-1)[0].max(dim=-1)[0].max(dim=-1)[0]
            elif len(x.shape) == 2:
                x_max = x_clone.abs().max(dim=-1)[0]
            elif len(x.shape) == 3:
                x_max = x_clone.abs().max(dim=0)[0].max(dim=0)[0]
            else:
                raise NotImplementedError

            delta = x_max
            for c in range(n_channels):
                if len(x.shape) == 3:
                    delta[c] = self.init_quantization_scale_symmetric(x_clone[:,:,c], channel_wise=False)
                else:
                    delta[c] = self.init_quantization_scale_symmetric(x_clone[c], channel_wise=False)
            if len(x.shape) == 4:
                delta = delta.view(-1, 1, 1, 1)

            elif len(x.shape) == 2:
                delta = delta.view(-1, 1)

            elif len(x.shape) == 3:
                delta = delta.view(1, 1, -1)

            else:
                raise NotImplementedError
        else:
            x_clone = x
            x_max = x_clone.max()
            x_min = x_clone.min()
            best_score = 1e+10
            for pct in [0.999, 0.9999, 0.99999]:         
                new_max, new_min = calculate_quantiles(x, pct)
                abs_m = torch.max(new_max.abs(), new_min.abs())
                x_q = self.quantize_symmetric(x_clone, abs_m)
                score = lp_loss(x_clone, x_q, p=2, reduction='all')
                if score < best_score:
                    best_score = score
                    delta = 2*abs_m / (2 ** self.n_bits - 1)
        return delta
    
    def quantize_symmetric(self, x, abs_m):
        delta = 2*abs_m / (2 ** self.n_bits - 1)
        x_float_q = torch.clamp(torch.round(x / delta), -self.n_levels/2, self.n_levels/2 - 1) * delta
        return x_float_q


class BaseLogQuantizer(nn.Module):
    def __init__(self, n_bits: int = 8, channel_wise: bool = False):
        super(BaseLogQuantizer, self).__init__()
        assert 2 <= n_bits <= 9, 'bitwidth not supported'
        self.n_bits = n_bits
        self.n_levels = 2 ** (self.n_bits - 1)
        self.delta = None
        self.inited = False
        self.channel_wise = channel_wise
        self.bias = 0
        self.bias_arr = None
        self.do_search = False
        self.evo_rounds = 100

    def set_bias_search(self, search: bool = False, rounds: int = 100):
        self.do_search = search
        self.evo_rounds = rounds

    def forward(self, x: torch.Tensor):
        if self.inited is False:
            self.bias_arr = bias_arr
            self.delta, self.bias = self.init_quantization_scale(x)
            self.inited = True

        if self.do_search is True:
            print("Start Searching Bias...")
            self.bias = self.search_bias(x)

        x_dequant = self.quantize(x, self.delta, self.bias)
        return x_dequant

    def search_bias(self, x: torch.Tensor):
        x_clone = x.clone().detach()
        self.bias_arr = torch.tensor(bias_arr, device=x.device)

        def get_score(bias):
            x_q = self.quantize(x_clone, self.delta, bias)
            return lp_loss(x_clone, x_q, p=2, reduction='all').item()

        current_scores = torch.tensor([get_score(bias) for bias in self.bias_arr])
        for iteration in range(self.evo_rounds):
            scale = max(0.1, 1.0 - iteration / self.evo_rounds)
            perturbation = (torch.rand_like(self.bias_arr) - 0.5) * self.bias_arr * scale
            perturbed_arr = self.bias_arr + perturbation
            new_scores = torch.tensor([get_score(bias) for bias in perturbed_arr])

            all_bias = torch.cat([self.bias_arr, perturbed_arr], dim=0)
            all_scores = torch.cat([current_scores, new_scores], dim=0)

            top_indices = torch.argsort(all_scores)[:len(self.bias_arr)]
            self.bias_arr = all_bias[top_indices]
            current_scores = all_scores[top_indices]

        return self.bias_arr[0].item()

    def init_quantization_scale(self, x: torch.Tensor):
        cur_bias = 0
        x_clone = x.clone().detach()
        delta = x_clone.abs().max()
        x_q = self.quantize(x_clone, delta, cur_bias)
        best_score = lp_loss(x_clone, x_q, p=2, reduction='all')

        for pct in [0.999, 0.9999, 0.99999]:
            for bias in bias_arr:
                try:
                    new_delta = torch.quantile((x_clone.abs() + bias).reshape(-1), pct)
                except RuntimeError:
                    new_delta = torch.tensor(np.percentile(
                        (x_clone.abs() + bias).reshape(-1).cpu(), pct * 100),
                        device=x_clone.device,
                        dtype=torch.float32)
                x_q = self.quantize(x_clone, new_delta, bias)
                score = lp_loss(x_clone, x_q, p=2, reduction='all')
                if score < best_score:
                    best_score = score
                    delta = new_delta
                    cur_bias = bias
        return delta, cur_bias

    def init_quantization_scale_matmul(self, x: torch.Tensor, v=None, v_q=None, search_k=None):
        cur_bias = 0
        x_clone = x.detach()
        delta_candidates = None
        if search_k is not None:
            delta_candidates = [x_clone.new_tensor(0.5)]
            for k in range(1, search_k + 1):
                step = 2.0 ** (-k)
                for candidate in (0.5 - step, 0.5 + step):
                    if candidate != 0:
                        delta_candidates.append(x_clone.new_tensor(candidate))
            delta = delta_candidates[0]
        else:
            delta = x_clone.abs().max()
        x_q = self.quantize(x_clone, delta, cur_bias)
        best_score = lp_loss(x_clone, x_q, p=2, reduction='all')

        if search_k is not None:
            for new_delta in delta_candidates[1:]:
                x_q = self.quantize(x_clone, new_delta, cur_bias)
                score = lp_loss(x_clone, x_q, p=2, reduction='all')
                if score < best_score:
                    best_score = score
                    delta = new_delta
            return delta, cur_bias

        for pct in [0.999, 0.9999, 0.99999]:
            for bias in bias_arr:
                try:
                    new_delta = torch.quantile((x_clone.abs() + bias).reshape(-1), pct)
                except RuntimeError:
                    new_delta = torch.tensor(np.percentile(
                        (x_clone.abs() + bias).reshape(-1).cpu(), pct * 100),
                        device=x_clone.device,
                        dtype=torch.float32)
                x_q = self.quantize(x_clone, new_delta, bias)
                score = lp_loss(x_clone, x_q, p=2, reduction='all')
                if score < best_score:
                    best_score = score
                    delta = new_delta
                    cur_bias = bias
        return delta, cur_bias

    def quantize(self, x, delta, bias):
        raise NotImplementedError("Subclasses must implement quantize method")


class Log2Quantizer(BaseLogQuantizer):
    def quantize(self, x, delta, bias):
        # self.set_bias_search(True,100)
        mask_zero = x < 0
        x1 = x.abs() + bias
        x_int = torch.round(-1 * (x1 / delta).log2())
        x_int[mask_zero] = x_int[mask_zero] * -1
        mask_1 = x_int >= self.n_levels
        mask_2 = x_int < self.n_levels * -1
        x_quant = torch.clamp(x_int, self.n_levels * -1, self.n_levels - 1)
        x_quant[mask_zero] = x_quant[mask_zero] * -1
        x_float_q = 2 ** (-1 * x_quant)
        x_float_q = x_float_q * delta - bias
        x_float_q[mask_1] = 0
        x_float_q[mask_2] = 0
        x_float_q[mask_zero] = x_float_q[mask_zero] * -1
        return x_float_q


class LogSqrt2Quantizer(BaseLogQuantizer):
    def quantize(self, x, delta, bias):
        from math import sqrt
        # self.set_bias_search(True, 100)
        mask_zero = x < 0
        x1 = x.abs() + bias
        x_int = torch.round(-1 * (x1 / delta).log2() * 2)
        x_int[mask_zero] = x_int[mask_zero] * -1
        mask_1 = x_int >= self.n_levels
        mask_2 = x_int < self.n_levels * -1
        x_quant = torch.clamp(x_int, self.n_levels * -1, self.n_levels - 1)
        x_quant[mask_zero] = x_quant[mask_zero] * -1
        odd_mask = (x_quant % 2) * (sqrt(2) - 1) + 1
        x_float_q = 2 ** (-1 * torch.ceil(x_quant / 2)) * odd_mask * delta - bias
        x_float_q[mask_1] = 0
        x_float_q[mask_2] = 0
        x_float_q[mask_zero] = x_float_q[mask_zero] * -1
        return x_float_q


class LogQurt2Quantizer(BaseLogQuantizer):
    def __init__(self, n_bits: int = 8, channel_wise: bool = False):
        super().__init__(n_bits, channel_wise)
        self.factor = None

    def _init_factor(self, device, dtype):
        if self.factor is None:
            self.factor = torch.ones(4, device=device, dtype=dtype)
            for i in range(1, 4):
                self.factor[i] = 2 ** (i / 4)

    def quantize(self, x, delta, bias):
        # self.set_bias_search(True, 100)
        self._init_factor(x.device, x.dtype)
        mask_zero = x < 0
        x1 = x.abs() + bias
        x_int = torch.round(-1 * (x1 / delta).log2() * 4)
        x_int[mask_zero] = x_int[mask_zero] * -1
        mask_1 = x_int >= self.n_levels
        mask_2 = x_int < self.n_levels * -1
        x_quant = torch.clamp(x_int, self.n_levels * -1, self.n_levels - 1)
        x_quant[mask_zero] = x_quant[mask_zero] * -1
        left_mask = x_quant % 4
        for i in range(4):
            i_idx = 3 - i
            left_mask[left_mask == i_idx] = self.factor[i_idx]
        x_float_q = 2 ** (-1 * torch.floor(x_quant / 4)) / left_mask * delta - bias
        x_float_q[mask_1] = 0
        x_float_q[mask_2] = 0
        x_float_q[mask_zero] = x_float_q[mask_zero] * -1
        return x_float_q


class ATQ(nn.Module):
    def __init__(self, n_bits: int = 8, channel_wise: bool = False, attn: bool = False, percentile: float = 95.0):
        super(ATQ, self).__init__()
        assert 2 <= n_bits <= 8, 'bitwidth not supported'
        self.primary_n_bits = n_bits
        if attn:
            self.primary_n_bits = n_bits + 1
        self.compensation_n_bits = n_bits
        self.channel_wise = channel_wise
        self.inited = False
        self.log_inited = False
        self.log_primary = Log2Quantizer(self.primary_n_bits, self.channel_wise)
        self.log_compensation = LogSqrt2Quantizer(self.compensation_n_bits, self.channel_wise)
        self.pct = percentile / 100
        self.threshold = None
        self.quantizer_arr = [Log2Quantizer, LogSqrt2Quantizer, LogQurt2Quantizer]
        self.do_search = False
        self.evo_rounds = 100

    def quantize(self, x, qtz1, qtz2):
        x1 = qtz1(x)
        r1 = x - x1
        try:
            threshold = torch.quantile(r1.abs().reshape(-1), self.pct)
        except RuntimeError:
            threshold = torch.tensor(np.percentile(
                r1.abs().reshape(-1).cpu(), self.pct * 100),
                device=r1.device,
                dtype=torch.float32)
        mask = r1.abs() <= threshold
        r1[mask] = 0
        x2 = qtz2(r1)
        x = x1 + x2
        return x

    def init_base(self, x: torch.Tensor):
        base1, base2 = None, None
        x_clone = x.clone().detach()
        quantizer_arr = [Log2Quantizer, LogSqrt2Quantizer, LogQurt2Quantizer]
        best_score = float('inf')
        for i in range(3):
            for j in range(3):
                x_q = self.quantize(
                    x_clone,
                    quantizer_arr[i](self.primary_n_bits, self.channel_wise),
                    quantizer_arr[j](self.compensation_n_bits, self.channel_wise)
                )
                score = lp_loss(x_clone, x_q, p=2, reduction='all')
                if score < best_score:
                    best_score = score
                    base1 = i
                    base2 = j
        return base1, base2

    def forward(self, x: torch.Tensor):
        if self.log_inited is False:
            self.log_inited = True
            i, j = self.init_base(x)
            self.log_primary, self.log_compensation = (
                self.quantizer_arr[i](self.primary_n_bits, self.channel_wise),
                self.quantizer_arr[j](self.compensation_n_bits, self.channel_wise)
            )
            if self.do_search:
                self.log_primary.set_bias_search(self.do_search, self.evo_rounds)
                self.log_compensation.set_bias_search(self.do_search, self.evo_rounds)

        x1 = self.log_primary(x)
        r1 = x - x1

        if self.inited is False:
            self.inited = True
            try:
                threshold = torch.quantile(r1.abs().reshape(-1), self.pct)
            except RuntimeError:
                threshold = torch.tensor(np.percentile(
                    r1.abs().reshape(-1).cpu(), self.pct * 100),
                    device=r1.device,
                    dtype=torch.float32)
            self.threshold = threshold

        mask = r1.abs() <= self.threshold
        r1[mask] = 0

        x2 = self.log_compensation(r1)
        x = x1 + x2
        if self.do_search:
            self.log_primary.do_search = False
            self.log_compensation.do_search = False
            self.do_search = False
        return x



class UniformQuantizer_DeMax(nn.Module):
    def __init__(self, n_bits: int = 8, channel_wise: bool = False):
        super(UniformQuantizer_DeMax, self).__init__()
        assert 2 <= n_bits <= 8, 'bitwidth not supported'
        self.n_bits = n_bits
        self.n_levels = 2 ** self.n_bits
        self.delta = None
        self.zero_point = None
        self.inited = False
        self.channel_wise = channel_wise
        self.quantizer = UniformQuantizer(n_bits=self.n_bits, channel_wise=False)

    def forward(self, x: torch.Tensor, x1 =None):
        x_dequant = self.init_quantization_uniform(x)
        return x_dequant

    def init_quantization_uniform(self, x):
        B,H,N,_ = x.shape
        self.zero_point = 0
        max_values, max_indices = torch.max(x, dim=3, keepdim=True)
        threshold_mask = (max_values >= 0)
        mask = torch.zeros_like(x, dtype=torch.bool)
        mask.scatter_(3, max_indices, threshold_mask)
        max_values = max_values.expand_as(x)
        sub_x = mask.float() * max_values
        x = x - sub_x
        max_values_1, max_indices_1 = torch.max(x, dim=3, keepdim=True)
        self.delta = max_values_1/(self.n_levels - 1)
        x_dequant = (torch.clamp(torch.round(x / self.delta) + self.zero_point, 0, self.n_levels - 1) - self.zero_point) * self.delta + sub_x
        return x_dequant


class DeMaxLog(nn.Module):
    def __init__(self, n_bits: int = 8, channel_wise: bool = False):
        super(DeMaxLog, self).__init__()
        assert 2 <= n_bits <= 8, 'bitwidth not supported'
        self.n_bits = n_bits
        self.channel_wise = channel_wise
        self.inited = False
        self.quantizer = Log2Quantizer(n_bits=self.n_bits, channel_wise=False)

    def forward(self, x: torch.Tensor, x1=None):
        return self.init_quantization_demax_log(x)

    def init_quantization_demax_log(self, x):
        max_values, max_indices = torch.max(x, dim=-1, keepdim=True)
        threshold_mask = (max_values >= 0)
        mask = torch.zeros_like(x, dtype=torch.bool)
        mask.scatter_(-1, max_indices, threshold_mask)

        x_dequant = x.clone()
        remaining_mask = ~mask
        if remaining_mask.any():
            x_remaining = x[remaining_mask]
            x_dequant[remaining_mask] = self.quantizer(x_remaining)

        x_dequant[mask] = x[mask]
        self.inited = self.quantizer.inited
        return x_dequant
    
