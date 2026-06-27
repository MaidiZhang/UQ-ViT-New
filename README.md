## UQ-ViT: Harmonizing Extreme Activations with Hardware-Friendly Uniform Quantization in Vision Transformers

Below are instructions for reproducing the classification results of UQ-ViT.

## Evaluation

- You can quantize and evaluate a single model using the following command:

```bash
python test.py [--model] [--dataset] [--w_bits] [--a_bits] [--post-softmax-quantizer] [--attn-atq-percentile] [--log-delta-search-K] [--visual]

optional arguments:
--model: Model architecture, the choises can be: 
    vit_small, vit_base, deit_tiny, deit_small, deit_base, swin_tiny, swin_small.
--dataset: Path to ImageNet dataset.
--w_bits: Bit-precision of weights, default=4.
--a_bits: Bit-precision of activation, default=4.
--post-softmax-quantizer: Quantizer used for post-softmax attention scores in `matmul2`.
    Available choices: no, uniform, demax, demaxlog, log2, logsqrt2, logqurt2, atq.
    Default: demax.
--attn-atq-percentile: Tail percentile used by ATQ residual compensation.
    This argument is only used when `--post-softmax-quantizer atq`, default=95.0.
--log-delta-search-K: Search Log2 attention delta from `0.5` and nonzero candidates `0.5 +/- 2^(-k)`, where k=1..K.

--visual: Save full-precision attention score heatmaps plus absolute and relative quantization error heatmaps for all blocks to `attn_debug_outputs`.
```

- Example: Quantize *DeiT-S* at W4/A4 precision:

```bash
python test.py --model deit_small --dataset <YOUR_DATA_DIR>
```

- Example: Disable quantization for post-softmax attention scores:

```bash
python test.py --model deit_small --dataset <YOUR_DATA_DIR> --post-softmax-quantizer no
```

- Example: Quantize post-softmax attention scores with asymmetric `UniformQuantizer`:

```bash
python test.py --model deit_small --dataset <YOUR_DATA_DIR> --post-softmax-quantizer uniform
```

- Example: Quantize post-softmax attention scores with `Log2Quantizer`:

```bash
python test.py --model deit_small --dataset <YOUR_DATA_DIR> --post-softmax-quantizer log2
```

- Example: Quantize post-softmax attention scores with `Log2Quantizer` and search delta from `0.5` plus nonzero `0.5 +/- 2^(-k)`, k=1..3:

```bash
python test.py --model deit_small --dataset <YOUR_DATA_DIR> --post-softmax-quantizer log2 --log-delta-search-K 3
```

- Example: Keep each attention-score row maximum and quantize the remaining values with `Log2Quantizer`:

```bash
python test.py --model deit_small --dataset <YOUR_DATA_DIR> --post-softmax-quantizer demaxlog
```

- Example: Quantize post-softmax attention scores with `LogSqrt2Quantizer`:

```bash
python test.py --model deit_small --dataset <YOUR_DATA_DIR> --post-softmax-quantizer logsqrt2
```

- Example: Quantize post-softmax attention scores with `ATQ`:

```bash
python test.py --model deit_small --dataset <YOUR_DATA_DIR> --post-softmax-quantizer atq
```

- Example: Quantize post-softmax attention scores with `LogQurt2Quantizer`:

```bash
python test.py --model deit_small --dataset <YOUR_DATA_DIR> --post-softmax-quantizer logqurt2
```

- Example: Visualize attention score quantization with the selected quantizer:

```bash
python test.py --model deit_small --dataset <YOUR_DATA_DIR> --post-softmax-quantizer log2 --visual
```

## Results

Below are the experimental results of our proposed UQ-ViT that you should get on ImageNet dataset.

| Model          | Prec. | Top-1(%) | Prec. | Top-1(%) |
|:--------------:|:-----:|:--------:|:-----:|:--------:|
| ViT-S (81.39)  | W4/A4 | 68.34    | W6/A6 | 80.71    |
| ViT-B (84.54)  | W4/A4 | 72.07    | W6/A6 | 83.81    |
| DeiT-T (72.21) | W4/A4 | 59.71    | W6/A6 | 71.17    |
| DeiT-S (79.85) | W4/A4 | 72.13    | W6/A6 | 79.07    |
| DeiT-B (81.80) | W4/A4 | 76.59    | W6/A6 | 81.45    |
| Swin-S (83.23) | W4/A4 | 79.93    | W6/A6 | 82.82    |
| Swin-B (85.27) | W4/A4 | 81.96    | W6/A6 | 84.99    |
