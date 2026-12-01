# LLM Routing

Can a classifier tell when a cheaper language model will answer a question correctly, before either model runs? This ECE1513 machine learning project evaluates that decision on 14,042 multiple-choice questions from RouterBench. The objective is to minimize answer-model cost while staying within **one percentage point** of the accuracy of always using GPT-4 Turbo.

On 2,106 held-out questions, **TF-IDF with logistic regression routed 275 questions to GPT-3.5 Turbo and saved 9.34%**. Accuracy went from 81.48% to 80.91%. A frozen MiniLM encoder saved more money with the same model pair, but its 1.33-point accuracy loss exceeded the target.

## Held-out results

Both model pairs use GPT-4 Turbo as the fallback. Each row uses a threshold fixed on the validation split. Savings use RouterBench’s historical per-request USD estimates and exclude the cost and latency of running the router.

| Lower-cost model | Router | Test accuracy | Loss vs. GPT-4 (points) | Cost saved |
| --- | --- | ---: | ---: | ---: |
| GPT-3.5 Turbo | Prompt length | 80.10% | 1.38 | 4.01% |
| GPT-3.5 Turbo | **TF-IDF** | **80.91%** | **0.57** | **9.34%** |
| GPT-3.5 Turbo | MiniLM | 80.15% | 1.33 | 12.42% |
| Mistral 7B | Prompt length | 80.86% | 0.62 | 0.44% |
| Mistral 7B | TF-IDF | 80.96% | 0.52 | 2.16% |
| Mistral 7B | MiniLM | 79.72% | 1.76 | 4.20% |

Of the 275 questions that TF-IDF sent to GPT-3.5, GPT-4 alone answered 19 correctly and GPT-3.5 alone answered seven correctly. That accounts for all 12 fewer correct answers. A paired bootstrap over question groups gave a 95% interval of **0.10 to 1.05 points** for the accuracy loss. The point estimate met the target on this test set, and the interval extends beyond it. [Full results](results/test_summary.csv) · [Bootstrap intervals](results/test_intervals.csv) · [Routing disagreements](results/test_route_overlap.csv)

![Validation threshold sweeps and frozen test results for GPT-3.5 and Mistral paired with GPT-4](results/cost_accuracy.png)

## Experiment design

- **Data.** The zero-shot RouterBench subset covers 57 English MMLU subjects. Each request has a prompt, correctness labels and costs for all three answer models. Normalized duplicates, including reordered answer choices, stay in one split. The fixed split contains 9,833 training, 2,103 validation and 2,106 test questions.
- **Features and labels.** The router sees only the question and its answer choices. The length baseline uses a word-count cutoff. Each learned router predicts the lower-cost model’s binary correctness using L2 logistic regression. One uses unigram TF-IDF and the other uses a frozen MiniLM encoder with 384-dimensional mean-pooled embeddings and a 256-token input limit.
- **Selection.** Each method and model pair selects the lowest-cost validation threshold satisfying the accuracy constraint. MiniLM with GPT-3.5 saved the most on validation. TF-IDF with GPT-3.5 had the largest observed test savings among the six frozen policies that met the target on test.
- **Scope.** This is an offline evaluation of recorded responses. The results describe these model versions on MMLU. [Model identifiers and split settings](config.json)

## Reproduce the experiment

Use Python 3.11 in a virtual environment. From the repository root on Windows PowerShell, run

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-minilm.txt
```

On Linux, create the environment with `python3.11 -m venv .venv`, activate it with `source .venv/bin/activate`, then run the same install command. The full pipeline works on CPU and uses CUDA for encoding when available.

```sh
python -m unittest discover -s tests
python prepare_data.py
python evaluate.py --split validation
python length_router.py
python train.py
python train.py --features minilm
python final_evaluation.py
python analyze_errors.py
```

The first run needs internet access to download the pinned dataset and encoder. The scripts verify the dataset and encoder weights by SHA-256. Subsequent runs reuse local files under `data/`. The training commands write fitted classifiers and validation sweeps to `results/`. Final evaluation generates per-question decisions and the summary figure. Error analysis computes the intervals and disagreement counts. The experiment requires no paid API calls.

## Presentation and sources

- [Classroom slides (PowerPoint)](presentation/ECE1513-routing.pptx) and [timed speaking script (PDF)](presentation/ECE1513-speaking-script.pdf).
- Hu et al., *RouterBench: A Benchmark for Multi-LLM Routing System*. [Paper](https://arxiv.org/abs/2403.12031) · [Pinned zero-shot dataset](https://huggingface.co/datasets/withmartian/routerbench/tree/784021482c3f320c6619ed4b3bb3b41a21424fcb)
- Frozen sentence encoder. [all-MiniLM-L6-v2, pinned revision](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)
