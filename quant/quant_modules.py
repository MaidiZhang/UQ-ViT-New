from copy import deepcopy
import os
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from .quantizer import (
    ATQ,
    DeMaxLog,
    Log2Quantizer,
    LogQurt2Quantizer,
    LogSqrt2Quantizer,
    UniformQuantizer_DeMax,
    UniformQuantizer,
    bias_arr,
)

GELU_MIN =  -0.16997122764587402

ATTN_SCORE_QUANTIZER_CHOICES = ("no", "uniform", "demax", "demaxlog", "log2", "logsqrt2", "logqurt2", "atq")


def _strip_attn_quant_params(input_quant_params):
    quant_params = deepcopy(input_quant_params)
    quant_params.pop('post_softmax_quantizer', None)
    quant_params.pop('demax_quant', None)
    quant_params.pop('atq_percentile', None)
    quant_params.pop('log_delta_search_k', None)
    quant_params.pop('visual', None)
    quant_params.pop('visual_dir', None)
    return quant_params


def _safe_filename(name):
    return re.sub(r'[^0-9A-Za-z_.-]+', '_', name)


def _select_heatmap_tensor(x):
    x = x.detach().float().cpu()
    while x.dim() > 2:
        x = x[0]
    return x


def _save_attn_diff_heatmap(fp_attn, quant_attn, output_dir, module_name, quantizer_name):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fp_attn = _select_heatmap_tensor(fp_attn)
    quant_attn = _select_heatmap_tensor(quant_attn)
    abs_diff = (fp_attn - quant_attn).abs()
    eps = torch.finfo(fp_attn.dtype).eps
    rel_diff = abs_diff / fp_attn.abs().clamp_min(eps)

    os.makedirs(output_dir, exist_ok=True)

    module_name = _safe_filename(module_name)
    quantizer_name = _safe_filename(quantizer_name)
    heatmaps = (
        (fp_attn, 'FP attention', '{}_{}_fp_attn.png'.format(module_name, quantizer_name)),
        (abs_diff, 'Abs diff', '{}_{}_diff.png'.format(module_name, quantizer_name)),
        (rel_diff, 'Relative diff', '{}_{}_relative_diff.png'.format(module_name, quantizer_name)),
    )

    for value, title, filename in heatmaps:
        fig, ax = plt.subplots(1, 1, figsize=(5, 4), constrained_layout=True)
        image = ax.imshow(value.numpy(), cmap='viridis')
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        fig.savefig(os.path.join(output_dir, filename), dpi=160)
        plt.close(fig)


def build_attn_score_quantizer(quantizer_name, input_quant_params):
    quantizer_name = quantizer_name.lower()
    quant_params = _strip_attn_quant_params(input_quant_params)
    atq_percentile = input_quant_params.get('atq_percentile', 95.0)

    if quantizer_name == "no":
        return None
    if quantizer_name == "uniform":
        return UniformQuantizer(**quant_params)
    if quantizer_name == "demax":
        return UniformQuantizer_DeMax(**quant_params)
    if quantizer_name == "demaxlog":
        return DeMaxLog(**quant_params)
    if quantizer_name == "log2":
        return Log2Quantizer(**quant_params)
    if quantizer_name == "logsqrt2":
        return LogSqrt2Quantizer(**quant_params)
    if quantizer_name == "logqurt2":
        return LogQurt2Quantizer(**quant_params)
    if quantizer_name == "atq":
        return ATQ(**quant_params, attn=True, percentile=atq_percentile)

    raise ValueError(
        "Unsupported attention score quantizer '{}'. Choose from {}.".format(
            quantizer_name, ", ".join(ATTN_SCORE_QUANTIZER_CHOICES)
        )
    )


def _set_quantizer_init_state(quantizer, inited=False):
    if hasattr(quantizer, 'inited'):
        quantizer.inited = inited
    if not inited and hasattr(quantizer, 'log_inited'):
        quantizer.log_inited = False
    if not inited:
        for sub_quantizer_name in ('log_primary', 'log_compensation'):
            sub_quantizer = getattr(quantizer, sub_quantizer_name, None)
            if sub_quantizer is not None:
                _set_quantizer_init_state(sub_quantizer, inited)


def _factor_pair(n):
    left = int(n ** 0.5)
    while left > 1:
        if n % left == 0:
            return left, n // left
        left -= 1
    return 1, n


def _kron_matmul(x, left, right):
    init_shape = x.shape
    x = x.reshape(-1, left.shape[0], right.shape[0])
    x = torch.matmul(x, right)
    x = torch.matmul(left.t(), x)
    return x.reshape(init_shape)


class KronAffineTransform(nn.Module):
    def __init__(self, size, use_shift=True, eps=1e-5):
        super(KronAffineTransform, self).__init__()
        left_size, right_size = _factor_pair(size)
        self.left = nn.Parameter(torch.eye(left_size, dtype=torch.float32))
        self.right = nn.Parameter(torch.eye(right_size, dtype=torch.float32))
        self.shift = nn.Parameter(torch.zeros(size, dtype=torch.float32), requires_grad=use_shift)
        self.use_shift = use_shift
        self.eps = eps
        self._eval_mode = False

    def _matrix_pair(self, inv_t=False, device=None, dtype=None):
        if self._eval_mode:
            left = self.left_inv_t if inv_t else self.left_matrix
            right = self.right_inv_t if inv_t else self.right_matrix
        elif inv_t:
            left_eye = torch.eye(self.left.shape[0], device=self.left.device, dtype=torch.float32)
            right_eye = torch.eye(self.right.shape[0], device=self.right.device, dtype=torch.float32)
            left = torch.linalg.inv(self.left.float() + self.eps * left_eye).t()
            right = torch.linalg.inv(self.right.float() + self.eps * right_eye).t()
        else:
            left = self.left
            right = self.right
        if device is not None or dtype is not None:
            left = left.to(device=device, dtype=dtype)
            right = right.to(device=device, dtype=dtype)
        return left, right

    def forward(self, x):
        left, right = self._matrix_pair(device=x.device, dtype=x.dtype)
        x = _kron_matmul(x, left, right)
        if self.use_shift:
            x = x + self.shift.to(device=x.device, dtype=x.dtype)
        return x

    def transform_weight(self, weight):
        left, right = self._matrix_pair(inv_t=True, device=weight.device, dtype=weight.dtype)
        return _kron_matmul(weight, left, right)

    def transform_bias(self, bias, transformed_weight):
        if not self.use_shift:
            return bias
        compensation = torch.matmul(
            self.shift.to(device=transformed_weight.device, dtype=transformed_weight.dtype),
            transformed_weight.t()
        )
        if bias is None:
            return -compensation
        return bias - compensation.to(device=bias.device, dtype=bias.dtype)

    def to_eval_mode(self):
        if self._eval_mode:
            return
        left = self.left.detach().float()
        right = self.right.detach().float()
        left_eye = torch.eye(left.shape[0], device=left.device, dtype=left.dtype)
        right_eye = torch.eye(right.shape[0], device=right.device, dtype=right.dtype)
        self.left_matrix = nn.Parameter(left, requires_grad=False)
        self.right_matrix = nn.Parameter(right, requires_grad=False)
        self.left_inv_t = nn.Parameter(torch.linalg.inv(left + self.eps * left_eye).t(), requires_grad=False)
        self.right_inv_t = nn.Parameter(torch.linalg.inv(right + self.eps * right_eye).t(), requires_grad=False)
        del self.left, self.right
        self._eval_mode = True

class QuantConv2d(nn.Conv2d):
    """
    Class to quantize weights of given convolutional layer
    """
    def __init__(self,   
                in_channels,
                out_channels,
                kernel_size,
                stride=1,
                padding=0,
                dilation=1,
                groups=1,
                bias=True,
                input_quant_params={},
                weight_quant_params={}):
        super(QuantConv2d, self).__init__(in_channels=in_channels,
                                          out_channels=out_channels,
                                          kernel_size=kernel_size,
                                          stride=stride,
                                          padding=padding,
                                          dilation=dilation,
                                          groups=groups,
                                          bias=bias)

        input_quant_params_conv = deepcopy(input_quant_params)
        input_quant_params_conv['n_bits'] = 8
        self.input_quantizer = UniformQuantizer(**input_quant_params_conv)
        self.weight_quantizer = UniformQuantizer(**weight_quant_params)
        self.use_input_quant = False
        self.use_weight_quant = False


    def __repr__(self):
        s = super(QuantConv2d, self).__repr__()
        s = "(" + s + "input_quant={}, weight_quant={})".format(self.use_input_quant, self.use_weight_quant)
        return s
    
    def set_quant_state(self, input_quant=False, weight_quant=False):
        self.use_input_quant = input_quant
        self.use_weight_quant = weight_quant

    def set_initquant_state(self, inited=False):
        self.input_quantizer.inited= inited
        self.weight_quantizer.inited = inited


    def forward(self, x):
        """
        using quantized weights to forward input x
        """
        if self.use_input_quant:
            x = self.input_quantizer(x)

        if self.use_weight_quant:
            w = self.weight_quantizer(self.weight)
        else:
            w = self.weight

        out = F.conv2d(
            x, 
            w, 
            self.bias, 
            self.stride, 
            self.padding, 
            self.dilation, 
            self.groups
        )
        return out


class QuantLinear(nn.Linear):
    """
    Class to quantize weights of given Linear layer
    """

    def __init__(self,
                 in_features,
                 out_features,
                 input_quant_params={},
                 weight_quant_params={},
                 norm_quant = False,
                 flat_quant = False):
        super(QuantLinear, self).__init__(in_features, out_features)
        self.input_quantizer = UniformQuantizer(**input_quant_params)
        self.weight_quantizer = UniformQuantizer(**weight_quant_params)
        self.weight_quantizer_gelu = UniformQuantizer(**weight_quant_params)
        self.flat_transform = KronAffineTransform(in_features) if flat_quant else None
        self.use_flat_transform = flat_quant
        if norm_quant:
            self.input_quantizer_obs = UniformQuantizer(**input_quant_params)
            obsever_quant_params = deepcopy(weight_quant_params)
            obsever_quant_params['symmetric'] = True
            self.observer = UniformQuantizer(**obsever_quant_params)

        self.use_input_quant = False
        self.use_weight_quant = False

        ### for normquant
        self.bias_x = 0
        self.norm_quant = norm_quant
        self.alph = 0


    def __repr__(self):
        s = super(QuantLinear, self).__repr__()
        s = "(" + s + "input_quant={}, weight_quant={})".format(self.use_input_quant, self.use_weight_quant)
        return s
    
    def set_quant_state(self, input_quant=False, weight_quant=False):
        self.use_input_quant = input_quant
        self.use_weight_quant = weight_quant

    def set_initquant_state(self, inited=False):
        self.input_quantizer.inited= inited
        self.weight_quantizer.inited = inited

    def set_flat_transform_state(self, enabled=True):
        self.use_flat_transform = enabled and self.flat_transform is not None
        self.set_initquant_state(False)

    def reparameterize_flat_transform(self):
        if self.flat_transform is None:
            return
        with torch.no_grad():
            transformed_weight = self.flat_transform.transform_weight(self.weight.data)
            transformed_bias = self.flat_transform.transform_bias(
                self.bias.data if self.bias is not None else None,
                transformed_weight
            )
            self.weight.data = transformed_weight.to(self.weight.data)
            if transformed_bias is not None:
                if self.bias is None:
                    self.bias = nn.Parameter(transformed_bias.to(self.weight.device, self.weight.dtype))
                else:
                    self.bias.data = transformed_bias.to(self.bias.data)
        self.use_flat_transform = False
        self.flat_transform.to_eval_mode()
        self.set_initquant_state(False)

    def forward(self, x):
        """
        using quantized weights to forward input x
        """

        w = self.weight
        bias = self.bias
        if self.use_flat_transform and self.flat_transform is not None:
            x = self.flat_transform(x)
            w = self.flat_transform.transform_weight(self.weight)
            bias = self.flat_transform.transform_bias(self.bias, w)

        if self.use_input_quant:

            if self.norm_quant:
                if len(x.shape) == 2:
                    raise NotImplementedError
                if self.input_quantizer.inited == False:

                    _ = self.observer(w.data.transpose(0,1).contiguous()) if self.observer.inited == False else None
                    weight_delta = self.observer.delta.reshape(-1)
                    weight_delta = weight_delta / torch.mean(weight_delta)
                    _ = self.input_quantizer_obs(x) if self.input_quantizer_obs.inited == False else None
                    act_delta = self.input_quantizer_obs.delta.reshape(-1)
                    act_zero_point = self.input_quantizer_obs.zero_point.reshape(-1)
                    act_min = -act_zero_point * act_delta
                    
                    target_delta = torch.mean(act_delta)
                    target_zero_point = torch.mean(act_zero_point)
                    target_min = -target_zero_point * target_delta
                    self.r = (act_delta / target_delta)**(1- self.alph) / (weight_delta)**self.alph

                    self.r = torch.ones_like(self.r).to(x.device) if self.alph == -1 else self.r
                    self.b = act_min / self.r - target_min
                    self.b = torch.zeros_like(self.b).to(x.device) if self.alph == -1 else self.b
                    self.input_quantizer.delta = target_delta
                    self.input_quantizer.zero_point = target_zero_point
                    bias_x = torch.mm(w * self.r.reshape(-1), self.b.reshape(-1,1)).reshape(-1)
                    self.bias_x = bias_x
                    self.input_quantizer.inited = True if self.alph == 0  else False
                    self.input_quantizer.inited =  False
                    self.input_quantizer.channel_wise = False
                    self.weight_quantizer.inited = False

                x = self.input_quantizer(x/self.r - self.b)
                w = self.weight_quantizer(w*self.r.reshape(-1))
            else:
                x = self.input_quantizer(x)

        
        if self.use_weight_quant:
            try:
                w
            except NameError:
                if self.norm_quant:
                    w = self.weight_quantizer(w*self.r.reshape(-1))
                else:
                    w = self.weight_quantizer(w)
        else:
            w = w
        out_bias = bias + self.bias_x if bias is not None else torch.tensor(self.bias_x, dtype=torch.float32).to(x.device)
        out = F.linear(x, weight=w, bias=out_bias)
        return out
        
class QuantLinear_no_b(nn.Linear):
    """
    Class to quantize weights of given Linear layer
    """

    def __init__(self,
                 in_features,
                 out_features,
                 input_quant_params={},
                 weight_quant_params={},
                 norm_quant = False,
                 flat_quant = False):
        super(QuantLinear_no_b, self).__init__(in_features, out_features)

        self.input_quantizer = UniformQuantizer(**input_quant_params)
        self.weight_quantizer = UniformQuantizer(**weight_quant_params)
        self.weight_quantizer_gelu = UniformQuantizer(**weight_quant_params)
        self.flat_transform = KronAffineTransform(in_features) if flat_quant else None
        self.use_flat_transform = flat_quant
        if norm_quant:
            obsever_quant_params = deepcopy(input_quant_params)
            self.input_quantizer_obs = UniformQuantizer(**obsever_quant_params)
            obsever_quant_params = deepcopy(weight_quant_params)
            obsever_quant_params['symmetric'] = True
            self.observer = UniformQuantizer(**obsever_quant_params)

        self.use_input_quant = False
        self.use_weight_quant = False

        self.bias_x = 0
        self.norm_quant = norm_quant
        self.alph = -1

    def __repr__(self):
        s = super(QuantLinear_no_b, self).__repr__()
        s = "(" + s + "input_quant={}, weight_quant={})".format(self.use_input_quant, self.use_weight_quant)
        return s
    
    def set_quant_state(self, input_quant=False, weight_quant=False):
        self.use_input_quant = input_quant
        self.use_weight_quant = weight_quant

    def set_initquant_state(self, inited=False):
        self.input_quantizer.inited= inited
        self.weight_quantizer.inited = inited

    def set_flat_transform_state(self, enabled=True):
        self.use_flat_transform = enabled and self.flat_transform is not None
        self.set_initquant_state(False)

    def reparameterize_flat_transform(self):
        if self.flat_transform is None:
            return
        with torch.no_grad():
            transformed_weight = self.flat_transform.transform_weight(self.weight.data)
            transformed_bias = self.flat_transform.transform_bias(
                self.bias.data if self.bias is not None else None,
                transformed_weight
            )
            self.weight.data = transformed_weight.to(self.weight.data)
            if transformed_bias is not None:
                if self.bias is None:
                    self.bias = nn.Parameter(transformed_bias.to(self.weight.device, self.weight.dtype))
                else:
                    self.bias.data = transformed_bias.to(self.bias.data)
        self.use_flat_transform = False
        self.flat_transform.to_eval_mode()
        self.set_initquant_state(False)

    def forward(self, x):
        """
        using quantized weights to forward input x
        """

        w = self.weight
        bias = self.bias
        if self.use_flat_transform and self.flat_transform is not None:
            x = self.flat_transform(x)
            w = self.flat_transform.transform_weight(self.weight)
            bias = self.flat_transform.transform_bias(self.bias, w)

        if self.use_input_quant:

            if self.norm_quant:
                if len(x.shape) == 2:
                    raise NotImplementedError               
                if self.input_quantizer.inited == False:
                    if abs(self.alph + 1) < 1e-5:
                        self.r = torch.ones(x.shape[2]).to(x.device)
                        self.b = 0
                        self.bias_x = 0
                    else:
                        _ = self.observer(w.data.transpose(0,1).contiguous()) if self.observer.inited == False else None
                        weight_delta = self.observer.delta.reshape(-1)
                        weight_delta = weight_delta / torch.mean(weight_delta)
                        if self.input_quantizer_obs.n_bits == 6:
                            act_delta = x.reshape(-1,x.shape[-1]).abs().max(dim = 0)[0].reshape(-1)
                        else:
                            _ = self.input_quantizer_obs(x)
                            act_delta = (_.reshape(-1,x.shape[-1])).abs().max(dim = 0)[0].reshape(-1)

                        act_delta = act_delta.clamp(0, None)
                        target_delta = torch.mean(act_delta) 
                        act_delta = act_delta.clamp(target_delta, None)
                        self.r = (act_delta / target_delta)**(1- self.alph) / (weight_delta)**self.alph
                        self.r = self.r.clamp(1, None)
                        self.r = torch.ones_like(self.r).to(x.device) if abs(self.alph + 1) < 1e-5 else self.r
                        self.b = 0
                        self.bias_x = 0

                    self.input_quantizer.inited =  False
                    self.input_quantizer.channel_wise = False
                    self.weight_quantizer.inited = False

                if abs(self.alph + 1) < 1e-5:
                    x = self.input_quantizer(x)
                else:  
                    x = x/self.r - self.b
                    x = self.input_quantizer(x)
                    w = self.weight_quantizer(w*self.r.reshape(-1))
 
            else:
                x = self.input_quantizer(x)

        if self.use_weight_quant:
            try:
                w
            except NameError:
                if self.norm_quant:
                    w = self.weight_quantizer(w*self.r.reshape(-1))
                else:
                    w = self.weight_quantizer(w)
        else:
            w = w
        out_bias = bias + self.bias_x if bias is not None else torch.tensor(self.bias_x, dtype=torch.float32).to(x.device)
        out = F.linear(x, weight=w, bias=out_bias)
        return out
    
class QuantMatMul(nn.Module):
    """
    Class to quantize weights of given Linear layer
    """
    def __init__(self,
                 input_quant_params={},
                 name='matmul',
                 visual=False,
                 visual_dir='attn_debug_outputs'):
        super(QuantMatMul, self).__init__()
        input_quant_params_matmul = deepcopy(input_quant_params)
        post_softmax_quantizer = input_quant_params_matmul.get('post_softmax_quantizer', None)
        if post_softmax_quantizer is None and input_quant_params_matmul.get('demax_quant', False):
            post_softmax_quantizer = 'demax'

        quant_params = _strip_attn_quant_params(input_quant_params_matmul)
        if post_softmax_quantizer is not None:
            self.quantizer_A = build_attn_score_quantizer(post_softmax_quantizer, input_quant_params_matmul)
        else:
            self.quantizer_A = UniformQuantizer(**quant_params)
        self.quantizer_B = UniformQuantizer(**quant_params)
        self.use_quantizer_A = post_softmax_quantizer != 'no'
        self.use_input_quant = False
        self.name = name
        self.log_delta_search_k = input_quant_params_matmul.get('log_delta_search_k', None)
        self.post_softmax_quantizer = post_softmax_quantizer if post_softmax_quantizer is not None else 'uniform'
        self.visual = visual
        self.visual_dir = visual_dir
        self.visual_saved = False
        self.log_delta_printed = False
        self.fp_attn_A = None
        self.fp_attn_V = None

    def __repr__(self):
        s = super(QuantMatMul, self).__repr__()
        s = "(" + s + "input_quant={})".format(self.use_input_quant)
        return s
    
    def set_quant_state(self, input_quant=False, weight_quant=False):
        self.use_input_quant = input_quant

    def set_initquant_state(self, inited=False):
        _set_quantizer_init_state(self.quantizer_A, inited)
        _set_quantizer_init_state(self.quantizer_B, inited)

    def set_fp_attn_inputs(self, A, V):
        self.fp_attn_A = A.detach()
        self.fp_attn_V = V.detach()

    def forward(self, A, B):
        if self.use_input_quant:
            if  self.use_quantizer_A:
                A_before_quant = A
                fp_attn_A = self.fp_attn_A
                if self.post_softmax_quantizer == 'log2' and not self.quantizer_A.inited:
                    target_A = fp_attn_A.to(device=A.device, dtype=A.dtype) if fp_attn_A is not None else A
                    self.quantizer_A.bias_arr = bias_arr
                    self.quantizer_A.delta, self.quantizer_A.bias = (
                        self.quantizer_A.init_quantization_scale_matmul(
                            target_A,
                            None,
                            None,
                            search_k=self.log_delta_search_k,
                        )
                    )
                    self.quantizer_A.inited = True
                    self.fp_attn_V = None
                    del target_A
                A = self.quantizer_A(A)
                if self.post_softmax_quantizer == 'log2' and not self.log_delta_printed:
                    delta = self.quantizer_A.delta
                    if torch.is_tensor(delta):
                        delta = delta.detach().float().cpu()
                        if delta.numel() == 1:
                            delta = delta.item()
                    print("{} Log2Quantizer delta: {}".format(self.name, delta))
                    self.log_delta_printed = True
                if self.visual and not self.visual_saved:
                    _save_attn_diff_heatmap(
                        fp_attn_A if fp_attn_A is not None else A_before_quant,
                        A,
                        self.visual_dir,
                        self.name,
                        self.post_softmax_quantizer,
                    )
                    self.visual_saved = True
                self.fp_attn_A = None
                self.fp_attn_V = None
                B = self.quantizer_B(B)
            else:
                A = A
                B = self.quantizer_B(B)
        out = A @ B
        return out
