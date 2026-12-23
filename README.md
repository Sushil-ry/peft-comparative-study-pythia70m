
# Comparative Study of Full Fine-Tuning, LoRA and QLoRA on Pythia-70M

A comparative experimental study of **Full Fine-Tuning, Low-Rank Adaptation (LoRA), and Quantized Low-Rank Adaptation (QLoRA)** for binary sentiment classification using the IMDb movie-review dataset.

The study evaluates predictive performance, trainable parameters, GPU memory consumption, training time, and checkpoint storage requirements across three random seeds.

## 1. Project Overview

Parameter-Efficient Fine-Tuning (PEFT) methods aim to adapt pretrained language models while reducing the number of trainable parameters and computational resources required.

This project compares three fine-tuning approaches:

1. **Full Fine-Tuning:** All model parameters, including the classification head, are updated during training.
2. **LoRA:** Low-rank trainable matrices are introduced into the model's attention projection layers while the pretrained base weights remain frozen.
3. **QLoRA:** The pretrained base model is loaded using 4-bit NormalFloat (NF4) quantization and fine-tuned using LoRA adapters.

The objective is to investigate the trade-offs between predictive performance, computational efficiency, memory consumption, and storage requirements.

## 2. Model and Dataset

| Component | Details |
|---|---|
| Base model | `EleutherAI/pythia-70m` |
| Architecture | GPT-NeoX |
| Dataset | IMDb Movie Reviews |
| Hugging Face dataset | `imdb` |
| Task | Binary sentiment classification |
| Classes | Negative (0), Positive (1) |
| Maximum sequence length | 256 tokens |
| Number of methods | 3 |
| Experimental seeds | 42, 123, 456 |

The original IMDb training partition is divided into training and validation subsets using a stratified 90:10 split. The official IMDb test partition is retained for final evaluation.

The best checkpoint is selected using validation macro-F1. The official test set is evaluated after checkpoint selection. Test examples are not used for model selection.

## 3. Mathematical Formulation

### 3.1 LoRA

LoRA represents the weight update of a pretrained layer using two low-rank matrices:

$$
W' = W + \Delta W = W + BA
$$

where:

- \(W\) is the pretrained weight matrix.
- \(\Delta W\) is the learned weight update.
- \(A\) and \(B\) are trainable low-rank matrices.
- \(r\) is the rank of the adaptation.

For a weight matrix with dimensions \(d_{\text{out}}\times d_{\text{in}}\), the number of trainable LoRA parameters is:

$$
N_{\text{LoRA}} = r(d_{\text{in}}+d_{\text{out}})
$$

This reduces the number of trainable parameters compared with updating the complete weight matrix.

### 3.2 QLoRA

QLoRA combines low-rank adaptation with quantization of the pretrained model.

The base model is loaded using 4-bit NF4 quantization, while LoRA adapters are trained.

The configuration uses:

- 4-bit NF4 quantization.
- Double quantization.
- LoRA adapters.
- Frozen quantized base-model weights.

### 3.3 Evaluation Metrics

**Accuracy**

$$
\text{Accuracy} =
\frac{TP+TN}{TP+TN+FP+FN}
$$

**Precision**

$$
\text{Precision} = \frac{TP}{TP+FP}
$$

**Recall**

$$
\text{Recall} = \frac{TP}{TP+FN}
$$

**F1-score**

$$
F_1 =
2\cdot
\frac{\text{Precision}\times\text{Recall}}
{\text{Precision}+\text{Recall}}
$$

**Macro-F1**

$$
F_{1,\text{macro}} =
\frac{F_{1,\text{positive}}+F_{1,\text{negative}}}{2}
$$

Here, TP, TN, FP, and FN represent true positives, true negatives, false positives, and false negatives, respectively.

### 3.4 Mean and Standard Deviation

Results are aggregated across three independent random seeds.

The mean is calculated as:

$$
\bar{x} = \frac{1}{3}\sum_{i=1}^{3}x_i
$$

The sample standard deviation is:

$$
s =
\sqrt{
\frac{\sum_{i=1}^{3}(x_i-\bar{x})^2}{3-1}
}
$$

Reported results use the format:

$$
\text{Mean}\pm\text{Sample Standard Deviation}
$$

## 4. Fine-Tuning Configuration

| Hyperparameter | Full Fine-Tuning | LoRA | QLoRA |
|---|---:|---:|---:|
| Learning rate | 3e-5 | 3e-4 | 3e-4 |
| Epochs | 3 | 4 | 4 |
| Per-device batch size | 2 | 2 | 2 |
| Gradient accumulation | 8 | 8 | 8 |
| Effective batch size | 16 | 16 | 16 |
| Maximum sequence length | 256 | 256 | 256 |
| LoRA rank | — | 8 | 8 |
| LoRA alpha | — | 16 | 16 |
| LoRA dropout | — | 0.05 | 0.05 |
| Target module | — | `query_key_value` | `query_key_value` |

QLoRA configuration:

- 4-bit NF4 quantization.
- Double quantization enabled.
- LoRA adapters for parameter-efficient training.

Each method is evaluated using three random seeds: 42, 123, and 456, resulting in nine full experimental runs.

## 5. Experimental Environment

The experiments were conducted using the following environment:

- Python 3.11
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- PEFT
- BitsAndBytes
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

**Hardware:**

- GPU: NVIDIA GeForce GTX 1650 Max-Q
- Dedicated GPU memory: 4 GB

## 6. Repository Structure

```text
peft_pythia70m_imdb_3methods/
│
├── configs/
│   └── experiment_grid.json
│
├── src/
│   ├── __init__.py
│   ├── data_utils.py
│   ├── metrics_utils.py
│   ├── model_factory.py
│   ├── run_experiments.py
│   └── train_eval.py
│
├── results/
│   ├── full_seed42_lr3e-05/
│   ├── full_seed123_lr3e-05/
│   ├── full_seed456_lr3e-05/
│   ├── lora_seed42_lr0.0003/
│   ├── lora_seed123_lr0.0003/
│   ├── lora_seed456_lr0.0003/
│   ├── qlora_seed42_lr0.0003/
│   ├── qlora_seed123_lr0.0003/
│   ├── qlora_seed456_lr0.0003/
│   │
│   ├── smoke_test/
│   │
│   └── analysis/
│       ├── run_level_metrics.csv
│       ├── method_summary_mean_std.csv
│       │
│       └── plots/
│           ├── checkpoint_size_comparison.png
│           ├── gpu_memory_comparison.png
│           ├── macro_f1_comparison.png
│           ├── roc_auc_comparison.png
│           └── training_time_comparison.png
│
├── .gitignore
├── plot_results.py
├── requirements.txt
├── run_all.py
├── statistical_analysis.py
└── README.md
```

Each completed experiment stores its metrics, test predictions, and best model artifact in its corresponding results directory.

## 7. Installation

Python 3.11 is recommended.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it using Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install torch torchvision torchaudio
pip install -r requirements.txt
```

Install a PyTorch build compatible with your CUDA environment.

QLoRA requires a working CUDA-enabled BitsAndBytes installation. If BitsAndBytes cannot load on your Windows setup, use a supported Linux/CUDA environment for QLoRA.

## 8. Running Experiments

### 8.1 Smoke Tests

Smoke tests verify that the training and evaluation pipeline works correctly. They are not used as final benchmark results.

```bash
python -m src.train_eval --method full --smoke_test

python -m src.train_eval --method lora --smoke_test

python -m src.train_eval --method qlora --smoke_test
```

### 8.2 Run the Complete Experiment Grid

```bash
python run_all.py
```

The default experiment grid runs all three methods using the three configured seeds, resulting in nine full experimental runs.

To run selected methods:

```bash
python run_all.py --methods full lora
```

To run an individual experiment:

```bash
python -m src.train_eval --method lora --seed 42
```

## 9. Evaluation and Statistical Analysis

The experiments collect the following measurements.

**Predictive performance**

- Accuracy
- Positive-class precision
- Recall
- Positive-class F1-score
- Macro-F1
- Balanced accuracy
- ROC-AUC

**Computational efficiency**

- Total parameters
- Trainable parameters
- Trainable parameter percentage
- Training time
- Peak allocated GPU memory
- Checkpoint storage size

Run the aggregation script:

```bash
python statistical_analysis.py
```

It generates:

- `run_level_metrics.csv`: Individual results for all completed runs.
- `method_summary_mean_std.csv`: Mean, sample standard deviation, and number of runs for each method.

Generate comparison plots:

```bash
python plot_results.py
```

The plots are saved in `results/analysis/plots/`.

## 10. Experimental Results

The following results were obtained from the nine completed experimental runs.

### 10.1 Predictive Performance

| Metric | Full Fine-Tuning | LoRA | QLoRA |
|---|---:|---:|---:|
| Test Accuracy | 0.8848 ± 0.0026 | 0.8513 ± 0.0081 | 0.8557 ± 0.0043 |
| Test Macro-F1 | **0.8848 ± 0.0026** | 0.8511 ± 0.0082 | 0.8557 ± 0.0043 |
| Test ROC-AUC | **0.9555 ± 0.0015** | 0.9316 ± 0.0071 | 0.9342 ± 0.0014 |

Full fine-tuning achieved the highest average predictive performance across the three seeds.

QLoRA achieved slightly higher average macro-F1 and ROC-AUC than LoRA in these experiments.

### 10.2 Parameter Efficiency

| Method | Trainable Parameters | Total Parameters | Trainable Percentage |
|---|---:|---:|---:|
| Full Fine-Tuning | 44,672,000 | 44,672,000 | 100% |
| LoRA | 99,328 | 44,771,328 | 0.2219% |
| QLoRA | 99,328 | 35,334,144 | 0.2811% |

LoRA and QLoRA train only 99,328 parameters, substantially fewer than full fine-tuning.

The QLoRA total parameter count reflects the quantized model representation reported by the implementation. Its trainable percentage should not be interpreted as directly equivalent to the LoRA percentage.

### 10.3 Computational Efficiency

| Measurement | Full Fine-Tuning | LoRA | QLoRA |
|---|---:|---:|---:|
| Training time (hours) | 2.054 | **1.873** | 2.976 |
| Peak GPU memory (MiB) | 904.74 | 304.41 | **191.03** |
| Checkpoint size (MiB) | 173.824 | 3.791 | 3.791 |

**Key observations:**

- LoRA reduced peak GPU memory consumption by approximately 66.4% compared with full fine-tuning.
- QLoRA reduced peak GPU memory consumption by approximately 78.9%.
- LoRA and QLoRA checkpoints were approximately 45.9 times smaller than the full fine-tuning checkpoint.
- LoRA had the shortest average training time.
- QLoRA had the lowest GPU memory consumption, but took longer to train in this experimental setup.

The adapter checkpoint sizes represent saved fine-tuning artifacts, not complete standalone model distributions.

## 11. Visual Results

The following plots summarize the comparison across the three methods. Bars represent the mean across three seeds, and error bars represent ±1 sample standard deviation.

### Checkpoint Size Comparison

![Checkpoint Size Comparison](results/analysis/plots/checkpoint_size_comparison.png)

### Peak GPU Memory Comparison

![Peak GPU Memory Comparison](results/analysis/plots/gpu_memory_comparison.png)

### Test Macro-F1 Comparison

![Test Macro-F1 Comparison](results/analysis/plots/macro_f1_comparison.png)

### Test ROC-AUC Comparison

![Test ROC-AUC Comparison](results/analysis/plots/roc_auc_comparison.png)

### Training Time Comparison

![Training Time Comparison](results/analysis/plots/training_time_comparison.png)

## 12. Conclusion

This study investigates the trade-offs between full fine-tuning and parameter-efficient fine-tuning methods on Pythia-70M for IMDb sentiment classification.

The experimental results suggest:

- **Full Fine-Tuning** achieved the best predictive performance.
- **LoRA** offered the best balance of training time, parameter efficiency, and predictive performance among the PEFT methods tested.
- **QLoRA** achieved the lowest GPU memory consumption, making it the most memory-efficient approach in this experiment, although its training time was higher.

The results are specific to the selected model, dataset, hardware, precision settings, and hyperparameters. Further experiments with larger models, different datasets, and additional seeds would be useful to investigate how these findings generalize.

## 13. Limitations

- The study uses a relatively small pretrained model (Pythia-70M).
- Experiments were conducted on a single GPU configuration.
- Each method was evaluated using three random seeds.
- Hyperparameters were selected for this experimental setup and may not be optimal for every method.
- The results should not be generalized to larger language models without further evaluation.
- The reported standard deviations describe variation across the three runs and do not establish statistical significance.

## 14. References

1. Hu et al. (2022). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
2. Dettmers et al. (2023). [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314).
3. [EleutherAI Pythia Models](https://huggingface.co/EleutherAI/pythia-70m).
4. [IMDb Dataset](https://huggingface.co/datasets/stanfordnlp/imdb).
5. [Hugging Face PEFT Documentation](https://huggingface.co/docs/peft/index).
