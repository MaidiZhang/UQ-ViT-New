import copy
import argparse
import time
from pickle import FALSE

import torch
import torch.nn as nn
from quant import *
from tqdm import tqdm
from utils import *
from timm.models.swin_transformer import PatchMerging, SwinTransformerBlock
from timm.models.vision_transformer import Block, PatchEmbed

def get_args_parser():
    parser = argparse.ArgumentParser(description="UQ-ViT", add_help=False)
    parser.add_argument("--model", default="deit_tiny",
                        choices=['vit_small', 'vit_base',
                            'deit_tiny', 'deit_small', 'deit_base', 
                            'swin_tiny', 'swin_small'],
                        help="model")
    parser.add_argument('--dataset', default="datasets/imagenet/",
                        help='path to dataset')
    parser.add_argument("--calib-batchsize", default=512,
                        type=int, help="batchsize of calibrate set")
    parser.add_argument("--calibrate", default=512,
                        type=int, help="num of calibrate set")   
    parser.add_argument("--val-batchsize", default=512,
                        type=int, help="batchsize of validation set")
    parser.add_argument("--num-workers", default=8, type=int,
                        help="number of data loading workers (default: 16)")
    parser.add_argument("--device", default="cuda", type=str, help="device")
    parser.add_argument("--print-freq", default=100,
                        type=int, help="print frequency")
    parser.add_argument("--seed", default=0, type=int, help="seed")

    parser.add_argument('--w_bits', default=4,
                        type=int, help='bit-precision of weights')
    parser.add_argument('--a_bits', default=4,
                        type=int, help='bit-precision of activation')
    parser.add_argument('--post-softmax-quantizer', default='log2',
                        choices=['no', 'uniform', 'demax', 'demaxlog', 'log2', 'logsqrt2', 'logqurt2', 'atq'],
                        help='quantizer for post-softmax attention scores')
    parser.add_argument('--attn-atq-percentile', default=95.0,
                        type=float, help='tail percentile used by ATQ attention quantizer')
    parser.add_argument('--log-delta-search-K', default=None, type=int,
                        help='search log2 attention delta from 0.5 and nonzero candidates 0.5 +/- 2^(-k), k=1..K')
    parser.add_argument('--visual', action='store_true',
                        help='save pre/post attention score quantization heatmaps to attn_debug_outputs')
    parser.add_argument('--flat-epochs', default=15, type=int,
                        help='epochs used to learn reversible affine transforms for qkv/proj/fc1/fc2')
    parser.add_argument('--flat-lr', default=1e-4, type=float,
                        help='learning rate for reversible affine transform calibration')

    return parser



def search_alph(alph_values, child_module, input_data, output_data, name, search_module, modules):
    best_score = 1e+10
    best_alph = 0
    for module in modules:
        set_quant_state(module, input_quant=True, weight_quant=True)

    with torch.inference_mode():
        for alph in alph_values:
            # torch.cuda.empty_cache()
            search_module.alph = alph
            for module in modules:
                set_initquant_state(module, False)
            output = child_module(input_data)
            score = lp_loss(output, output_data, p=2, reduction='all')
            if score < best_score:
                best_score = score
                best_alph = alph
        search_module.alph = best_alph

        if (len(alph_values) > 1):
            for module in modules:
                set_initquant_state(module, False)
            output = child_module(input_data)  
            score = lp_loss(output, output_data, p=2, reduction='all')  
        else:
            pass
        if (score - best_score).abs() < 1e-5:
            print("name: ", name, "best_alph: ", best_alph, "best_score: ", best_score)  
        else:
            print("error")
            print("name: ", name, "best_alph: ", best_alph, "best_score: ", best_score)   
            
        for module in modules:
            set_initquant_state(module, True)


def train_flat_transform(child_module, input_data, output_data, name, target_module, modules, epochs, lr):
    if epochs <= 0 or getattr(target_module, 'flat_transform', None) is None:
        return

    for module in modules:
        set_quant_state(module, input_quant=True, weight_quant=True)
        set_initquant_state(module, False)
    target_module.set_flat_transform_state(True)

    for param in child_module.parameters():
        param.requires_grad = False
    trainable_params = list(target_module.flat_transform.parameters())
    for param in trainable_params:
        param.requires_grad = True

    optimizer = torch.optim.AdamW(trainable_params, lr=lr)
    child_module.eval()
    for epoch in range(epochs):
        for module in modules:
            set_initquant_state(module, False)
        optimizer.zero_grad(set_to_none=True)
        output = child_module(input_data)
        loss = lp_loss(output, output_data, p=2, reduction='all')
        loss.backward()
        optimizer.step()

    target_module.reparameterize_flat_transform()
    for module in modules:
        set_quant_state(module, input_quant=True, weight_quant=True)
        set_initquant_state(module, False)
    print("name: ", name, "flat_transform: ", target_module.__class__.__name__, "loss: ", loss.detach())


def collect_fp_matmul2_inputs(model, data):
    matmul2_inputs = []
    handles = []

    def save_matmul2_input(module, input_batch, output_batch):
        A, V = input_batch
        matmul2_inputs.append((A.detach().cpu(), V.detach().cpu()))

    for name, module in model.named_modules():
        if name.endswith('matmul2'):
            handles.append(module.register_forward_hook(save_matmul2_input))

    with torch.inference_mode():
        _ = model(data)

    for handle in handles:
        handle.remove()

    torch.cuda.empty_cache()
    return matmul2_inputs


def set_fp_matmul2_inputs(q_model, fp_matmul2_inputs):
    fp_iter = iter(fp_matmul2_inputs)
    bound = 0
    for name, module in q_model.named_modules():
        if name.endswith('matmul2') and hasattr(module, 'set_fp_attn_inputs'):
            A, V = next(fp_iter)
            module.set_fp_attn_inputs(A, V)
            bound += 1
    if bound != len(fp_matmul2_inputs):
        raise RuntimeError("Bound {} fp matmul2 inputs, but collected {}.".format(bound, len(fp_matmul2_inputs)))


def apply_layernorm_reparameterization(q_model, model_name):
    module_dict = {}
    q_model_slice = q_model.layers if 'swin' in model_name else q_model.blocks

    for name, module in q_model_slice.named_modules():
        module_dict[name] = module
        if not isinstance(module, nn.LayerNorm):
            continue

        idx = name.rfind('.')
        father_name = name[:idx] if idx != -1 else ''
        if father_name not in module_dict:
            raise RuntimeError("father module {} not found".format(father_name))
        father_module = module_dict[father_name]

        if 'norm1' in name:
            next_module = father_module.attn.qkv
        elif 'norm2' in name:
            next_module = father_module.mlp.fc1
        else:
            next_module = father_module.reduction

        act_delta = next_module.input_quantizer.delta.reshape(-1)
        act_zero_point = next_module.input_quantizer.zero_point.reshape(-1)
        act_min = -act_zero_point * act_delta

        target_delta = torch.mean(act_delta)
        target_zero_point = torch.mean(act_zero_point)
        target_min = -target_zero_point * target_delta

        r = act_delta / target_delta
        b = act_min / r - target_min

        module.weight.data = module.weight.data / r
        module.bias.data = module.bias.data / r - b

        next_module.weight.data = next_module.weight.data * r
        bias_compensation = torch.mm(next_module.weight.data, b.reshape(-1, 1)).reshape(-1)
        if next_module.bias is not None:
            next_module.bias.data = next_module.bias.data + bias_compensation
        else:
            next_module.bias = nn.Parameter(torch.empty(next_module.out_features, device=b.device))
            next_module.bias.data = bias_compensation

        next_module.input_quantizer.channel_wise = False
        next_module.input_quantizer.delta = target_delta
        next_module.input_quantizer.zero_point = target_zero_point
        next_module.weight_quantizer.inited = False


def main():
    print(args)
    if args.log_delta_search_K is not None and args.log_delta_search_K < 1:
        raise ValueError("--log-delta-search-K must be a positive integer")
    seed(args.seed)

    model_zoo = {
        'vit_tiny' : 'deit_tiny_patch16_224',
        'vit_small' : 'vit_small_patch16_224',
        'vit_base' : 'vit_base_patch16_224',

        'deit_tiny' : 'deit_tiny_patch16_224',
        'deit_small': 'deit_small_patch16_224',
        'deit_base' : 'deit_base_patch16_224',

        'swin_tiny' : 'swin_tiny_patch4_window7_224',
        'swin_small': 'swin_small_patch4_window7_224',
        'swin_base': 'swin_base_patch4_window7_224',
    }
    
    device = torch.device(args.device)
    print('Building model ...')
    model = build_model(model_zoo[args.model])
    model.to(device)
    model.eval()
    # Build criterion
    criterion = nn.CrossEntropyLoss().to(device)
    # Build dataloader
    print('Building dataloader ...')
    train_loader, val_loader = build_dataset(args)
    calib_dataset = []
    for data, target in train_loader:
        calib_data = data
        calib_dataset.append([calib_data.to(device), target.to(device)])
        if len(calib_dataset) * args.calib_batchsize >= args.calibrate:
            break

    wq_params = {'n_bits': args.w_bits, 'channel_wise': True}
    aq_params = {'n_bits': args.a_bits, 'channel_wise': False}
    q_model = quant_model(
        copy.deepcopy(model),
        input_quant_params=aq_params,
        weight_quant_params=wq_params,
        post_softmax_quantizer=args.post_softmax_quantizer,
        atq_percentile=args.attn_atq_percentile,
        log_delta_search_k=args.log_delta_search_K,
        visual=args.visual,
        visual_dir='attn_debug_outputs',
        flat_quant=True
    )
    q_model.to(device)
    q_model.eval()
    
    def recon_model(module: nn.Module, fp_module: nn.Module, name_module = None):

        for name, child_module in module.named_children():

            if isinstance(child_module, (PatchEmbed, )):
                input_data, _ = save_inp_oup_data(q_model, child_module, calib_dataset[0][0], store_inp=True, store_oup=False, bs=args.calib_batchsize)
                set_quant_state(child_module, input_quant=True, weight_quant=True)
                output_data = child_module(input_data)

            elif isinstance(child_module, (Block, SwinTransformerBlock)):
                input_data, _ = save_inp_oup_data(q_model, child_module, calib_dataset[0][0], store_inp=True, store_oup=False, bs=args.calib_batchsize)
                _, output_data = save_inp_oup_data(model, getattr(fp_module, name), calib_dataset[0][0], store_inp=False, store_oup=True, bs=args.calib_batchsize)
    
                attn = child_module.attn
                qkv = attn.qkv
                proj = attn.proj
                matmul1 = attn.matmul1
                matmul2 = attn.matmul2
                fc1 = child_module.mlp.fc1
                fc2 = child_module.mlp.fc2
                ###quantize norm1 
                print("start quant normqkv")
                alph_values = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]
                matmul2.use_quantizer_A = False
                search_alph(alph_values, child_module, input_data, output_data, name, qkv, [qkv, matmul1, matmul2])
                train_flat_transform(child_module, input_data, output_data, name + ".qkv", qkv, [qkv, matmul1, matmul2], args.flat_epochs, args.flat_lr)
                matmul2.use_quantizer_A = True
                matmul2.quantizer_A.inited= False
                
                #quantize proj
                print("start quant normproj")
                alph_values = [-1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1] 
                search_alph(alph_values, child_module, input_data, output_data, name, proj, [proj])
                train_flat_transform(child_module, input_data, output_data, name + ".proj", proj, [proj], args.flat_epochs, args.flat_lr)
                set_quant_state(proj, input_quant=True, weight_quant=True)

                print("start quant normfc1")
                alph_values = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]
                search_alph(alph_values, child_module, input_data, output_data, name, fc1, [fc1])
                train_flat_transform(child_module, input_data, output_data, name + ".fc1", fc1, [fc1], args.flat_epochs, args.flat_lr)

                print("start quant normfc2")
                alph_values = [-1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1] if args.calib_batchsize >=256 else [-1]
                search_alph(alph_values, child_module, input_data, output_data, name, fc2, [fc2])
                train_flat_transform(child_module, input_data, output_data, name + ".fc2", fc2, [fc2], args.flat_epochs, args.flat_lr)
  
                set_quant_state(child_module, input_quant=True, weight_quant=True)
            
            elif isinstance(child_module, PatchMerging):
                input_data, _ = save_inp_oup_data(q_model, child_module, calib_dataset[0][0], store_inp=True, store_oup=False, bs=args.calib_batchsize)
                _, output_data = save_inp_oup_data(model, getattr(fp_module, name), calib_dataset[0][0], store_inp=False, store_oup=True, bs=args.calib_batchsize)
                reduction = child_module.reduction
                alph_values = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]
                search_alph(alph_values, child_module, input_data, output_data, name, reduction, [reduction])
                set_quant_state(child_module, input_quant=True, weight_quant=True)

            elif getattr(fp_module, name, None) is not None:
                recon_model(child_module, getattr(fp_module, name), name) 

    recon_model(q_model, model)

    set_quant_state(q_model, input_quant=True, weight_quant=True)
    with torch.inference_mode():
        calib_data = calib_dataset[0][0].to(device)
        fp_matmul2_inputs = collect_fp_matmul2_inputs(model, calib_data)
        set_fp_matmul2_inputs(q_model, fp_matmul2_inputs)
        del fp_matmul2_inputs
        _ = q_model(calib_data)

    apply_layernorm_reparameterization(q_model, args.model)

    set_quant_state(q_model, input_quant=True, weight_quant=True)
    with torch.inference_mode():
        for calib_data in tqdm(calib_dataset, desc="Calibration Progress", unit="batch"):
            calib_data = calib_data[0].to(device)
            _ = q_model(calib_data)
            break
    set_quant_state(q_model, input_quant=True, weight_quant=True)
    # Validate the quantized model
    print("Validating ...")
    val_loss, val_prec1, val_prec5 = validate(
        args, val_loader, q_model, criterion, device
    )   

def validate(args, val_loader, model, criterion, device):
    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    # Switch to evaluate mode
    model.eval()

    val_start_time = end = time.time()
    for i, (data, target) in enumerate(val_loader):
        target = target.to(device)
        data = data.to(device)
        target = target.to(device)

        with torch.inference_mode():
            output = model(data)
        loss = criterion(output, target)

        # Measure accuracy and record loss
        prec1, prec5 = accuracy(output.data, target, topk=(1, 5))
        losses.update(loss.data.item(), data.size(0))
        top1.update(prec1.data.item(), data.size(0))
        top5.update(prec5.data.item(), data.size(0))

        # Measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            print(
                "Test: [{0}/{1}]\t"
                "Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t"
                "Loss {loss.val:.4f} ({loss.avg:.4f})\t"
                "Prec@1 {top1.val:.3f} ({top1.avg:.3f})\t"
                "Prec@5 {top5.val:.3f} ({top5.avg:.3f})".format(
                    i,
                    len(val_loader),
                    batch_time=batch_time,
                    loss=losses,
                    top1=top1,
                    top5=top5,
                )
            )
    val_end_time = time.time()
    print(" * Prec@1 {top1.avg:.3f} Prec@5 {top5.avg:.3f} Time {time:.3f}".format(
        top1=top1, top5=top5, time=val_end_time - val_start_time))

    return losses.avg, top1.avg, top5.avg


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.reshape(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser('UQ-ViT', parents=[get_args_parser()])
    args = parser.parse_args()
    main()
