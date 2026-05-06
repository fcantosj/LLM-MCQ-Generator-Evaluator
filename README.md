# Museum MCQ Generation & Evaluation

Automatic generation and LLM-based evaluation of multiple-choice questions (MCQs) for museum exhibition contexts. This repository accompanies the paper:

> **"Automated Multiple-Choice Question Generation and Difficulty Calibration Using Large Language Models in Museum Settings"**

---

## Overview

The system generates MCQs about artists at three difficulty levels (*easy*, *medium*, *hard*) across a 3×3 factorial design:

| Factor | Levels |
|---|---|
| **Prompting strategy** | `role-based`, `few-shot`, `hybrid` |
| **Generation methodology** | `bloom`, `semantic`, `mix` |
| **Difficulty level** | `easy`, `medium`, `hard` |

Questions are evaluated by three LLM judges (Llama, Phi, Qwen) using a unified scoring prompt. Statistical analysis validates whether generated difficulty levels are correctly ordered.

---

## Repository Structure

```
museum-mcq/
├── services/
│   ├── question_generator.py   # Parallel MCQ generation with semantic deduplication
│   ├── evaluation.py           # LLM-as-Judge evaluation pipeline
│   ├── info_retrieval.py       # Artist info retrieval via Tavily + RAG
│   ├── vector_store_service.py # Pinecone vector store interface
│   └── llm_provider.py        # Ollama LLM factory
├── prompts/
│   ├── question_prompt.py      # All generation prompt templates (3×3 grid)
│   ├── evaluation_prompt.py    # Evaluation prompt templates
│   ├── infoRetrieval_prompt.py # Info retrieval prompts
│   └── audioguide_prompt.py   # Audio guide generation prompts
├── models/
│   └── artists.py             # Pydantic models (Question, Artist enum)
├── analysis/
│   ├── three_way_anova.py     # Three-factor ANOVA (level × methodology × prompt)
│   ├── per_config_stats.py    # Per-configuration Kruskal-Wallis, Dunn + Spearman
│   └── plots.py               # Heatmap and boxplot figures
├── main.py                    # CLI entry point
├── requirements.txt
└── .env.example
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env with your API keys and Ollama URL
```

### 3. Required services

- **Ollama** – local LLM inference (Llama 3.1, Phi-4, Qwen 2.5)
- **Pinecone** – vector store for RAG context
- **Tavily** – web search for artist information retrieval

---

## Usage

### Generate questions

```bash
python main.py
# Select option 1 → choose difficulty, prompting strategy, and methodology
```

### Evaluate questions

```bash
python main.py
# Select option 2 → choose the same configuration used for generation
```

### Run statistical analysis

```bash
# Three-factor ANOVA across all configurations
python analysis/three_way_anova.py

# Per-configuration difficulty ordering tests
python analysis/per_config_stats.py

# Generate figures
python analysis/plots.py
```

---

## Data Layout

Evaluation results are expected at:

```
data/
├── questions/{prompt_type}/{methodology}/{artist}-{level}.json
└── evaluation-{LLM}/{prompt_type}/{methodology}/{prompt_type}-{methodology}-{level}.json
```

---

## Prompting Strategies

| Strategy | Description |
|---|---|
| `role-based` | LLM assigned the role of museum curator |
| `few-shot` | Three in-context examples provided |
| `hybrid` | Role assignment + in-context examples |

## Generation Methodologies

| Methodology | Description |
|---|---|
| `bloom` | Questions aligned to Bloom's Taxonomy cognitive levels |
| `semantic` | Distractors designed by cosine-similarity proximity to correct answer |
| `mix` | Combines Bloom cognitive framing with semantic distractor design |

---

## Citation

If you use this code, please cite:

```bibtex
@article{,
  title   = {},
  author  = {},
  journal = {},
  year    = {2025}
}
```
