# RubSE: Rubrics as Visual-Repair Context for Self-Evolving UI-to-Code Generation

[Paper](https://arxiv.org/abs/2608.24138) · [Project page](https://tyxiong23.github.io/rubse) · [NeurIPS'26 LCFM poster](assets/rubse-lcfm26-poster.pdf)

![RubSE method overview](assets/method.png)

Vision-language models can turn a UI screenshot into HTML/CSS, and rendering the code gives a natural signal for test-time self-evolution. Yet naïve self-evolution is unstable: a local code edit propagates through layout, style, and component dependencies, so fixing one mismatch often degrades regions that were already faithful.

RubSE (**Rub**ric-guided **S**elf-**E**volution) turns visual feedback into structured rubrics that serve as repair context. Rubrics make each visual repair targeted while still allowing flexible exploration across different visual aspects. In each round, **EVOLVE** proposes candidate rubrics for the remaining mismatches, each a ⟨title, type, description⟩ object typed by one of five visual aspects. **SELECT** picks the most important rubric, and **IMPROVE** revises the HTML/CSS toward that single target. **HISTORY** stores the selected rubrics, so later EVOLVE steps avoid repeating them. Together, these steps enable robust and consistent iterative self-evolution for UI-to-code generation. Across six VLMs and three benchmarks, RubSE reliably improves over the initial generation and outperforms naïve self-evolution in 15 of 18 final-round settings.

![Qualitative comparison of naïve self-evolution and RubSE](assets/qualitative.png)

**(a)** In one round, naïve self-evolution fixes the gray bar, but changes the page scale and bar length. With the rubric shown, RubSE left-aligns the header branding and keeps the rest of the layout. **(b)** GPT-5.2 trajectories on one page. Naïve self-evolution oscillates. Its round-5 edit distorts the cookie modal's scale, and later rounds do not resolve the error. RubSE repairs one target per round. When its round-4 scaling edit misplaces the cookie modal, the next round corrects it. Screenshots are from Figure 1 and Table 11 of the paper.


## Installation

```bash
git clone https://github.com/tyxiong23/RubSE.git
cd RubSE
conda create -n rubse python=3.12 -y
conda activate rubse

pip install -e .
# To also serve the Qwen models locally (Linux, NVIDIA GPUs), install with vLLM 0.19.0 instead:
# pip install -e ".[vllm]" --extra-index-url https://download.pytorch.org/whl/cu129

playwright install chromium
cp .env.example .env
```

Fill in `OPENAI_API_KEY` and `OPENAI_BASE_URL` (the API root, e.g. `https://api.openai.com/v1`) in `.env`. The API models and the judge use this OpenAI-compatible endpoint. Model IDs are set in the experiment scripts (`model=`) and in `scripts/eval.sh` (`judge_model=`).

To run a Qwen model, start its vLLM server in a separate terminal. `QWEN_TP_SIZE` sets the number of GPUs (default 4, as in the paper). Qwen3.5-9B also fits on one 48 GB GPU with `QWEN_TP_SIZE=1`.

```bash
bash scripts/serve_qwen.sh qwen3-vl-32b      # port 8001
bash scripts/serve_qwen.sh qwen3.5-9b        # port 8002
bash scripts/serve_qwen.sh qwen3.6-35b-a3b   # port 8003
```

## Usage

### Data preparation

Put the three benchmarks under `data/`. Copy UI2Code-Real and Design2Code from [UI2Code_N](https://github.com/zai-org/UI2Code_N/tree/2f3c0f54e74aa317402d9efa7c0262c531be654d/evaluation/data), and download Design2Code-HARD from [Hugging Face](https://huggingface.co/datasets/SALT-NLP/Design2Code-HARD):

```bash
curl -L --create-dirs https://huggingface.co/datasets/SALT-NLP/Design2Code-HARD/resolve/main/Design2Code-HARD.zip -o data/Design2Code-HARD.zip
unzip -q data/Design2Code-HARD.zip -d data -x "__MACOSX/*"
```

```
data/
├── UI2Code-Real/
├── Design2Code/
└── Design2Code-HARD/
```

### Experiments

Each model has one script in `scripts/exp/`. It runs Direct generation, naïve self-evolution, and RubSE on all three benchmarks. Run it from the repository root.

```bash
bash scripts/exp/<model-name>.sh
# e.g. bash scripts/exp/gpt-5.4.sh
```

An experiment script calls `scripts/direct.sh`, `scripts/naive.sh`, and `scripts/rubse.sh`. After every round, these call `scripts/eval.sh`, which renders the HTML in Chromium, following UI2Code_N, and judges each screenshot against its reference. Outputs are saved in `outputs/<model>/<dataset>/<method>/round_<k>/`. At the end, `python -m rubse.summarize` writes the scores to `outputs/summary/summary.md`.

## Citation

```bibtex
@article{xiong2026rubse,
  title   = {Rubrics as Visual-Repair Context for Self-Evolving UI-to-Code Generation},
  author  = {Xiong, Tianyi and Yang, Zhengyuan and Wang, Xiaofei and Lin, Chung-Ching
             and Ma, Ruichun and Lin, Kevin and Wang, Zhendong and Li, Linjie
             and Liu, Chenxi and Chen, Ruibo and Duraiswami, Ramani and Huang, Heng
             and Wang, Lijuan},
  journal = {arXiv preprint arXiv:2608.24138},
  year    = {2026},
  url     = {https://arxiv.org/abs/2608.24138}
}
```

We adopt the benchmark data and evaluation pipeline of [UI2Code_N](https://github.com/zai-org/UI2Code_N) and [Design2Code](https://github.com/SALT-NLP/Design2Code).
