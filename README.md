# EC FAQ Bot

FastAPI-based RAG chatbot for Bangladesh Election Commission NID and voter
registration queries. Uses E5 embeddings, a tag classifier, and optional
LLM-based routing for low-confidence cases.

## Installation

```bash
pip install -r requirements.txt
# Optional (Linux + CUDA):
# pip install -r requirements-linux-cuda.txt
```

## Dataset Structure

Core files in `full_dataset/`:

| File | Columns | Purpose |
|------|---------|---------|
| `question_tag.csv` | `question`, `tag` | Training questions mapped to tags |
| `tag_answer.csv` | `tag`, `answer` | Single source of truth for answers |
| `evaluation/sts_eval_updated.csv` | `question`, `tag` | Default evaluation set |
| `config/canonical_tag_examples.json` | JSON | Canonical tag examples for LLM routing |

This separation allows updating answers without regenerating embeddings.

## Training and Preflight

```bash
# Validate artifacts and auto-rebuild missing/stale models
python e5/preflight_check.py
```

Manual pipeline:

```bash
# 1) Generate n-gram features
python e5/featurizer/generate_features.py --top-k 20 --auto-clean --force-overwrite

# 2) Train tag classifier
python e5/training/train_tag_classifier.py \
  --models full_dataset/models/tag_classifier \
  --ngram-mode manual \
  --epochs 100 \
  --batch-size 64 \
  --lr 0.001 \
  --patience 15 \
  --force

# 3) Build FAISS index
python e5/training/build_faiss_indices.py
```

## Run Server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

## Evaluation

The evaluation script hits the running API at `http://localhost:8000/ec_bot/`.

```bash
# With inline GPT-5.2 analysis (modifies CSVs + retrains)
python scripts/evaluation_script.py

# Evaluation only (no GPT calls, no data changes)
python scripts/evaluation_script.py --no-gpt
```

Outputs are written to `evaluation_logs/`.

## Data Cleaning Agent (Optional)

The LangGraph cleaning agent iteratively evaluates, calls GPT-5.2 for error
analysis, edits data, and retrains until accuracy improves or limits are hit.

```bash
# Analyze + apply changes
python scripts/pipeline_cleaning_agent.py --max-iterations 10

# Dry run (no file edits)
python scripts/pipeline_cleaning_agent.py --dry-run
```

Backups are stored under `backups/`.

## Pipeline Mode Configuration

Edit `e5/dual_signal_config.py` to set the pipeline mode via weights:

```python
@dataclass
class RankerConfig:
    # Set classifier weight to 0 for STS-only mode
    weights: Dict[str, float] = field(default_factory=lambda: {"sts": 1, "classifier": 0})

    # Or use both signals with weighted fusion
    # weights: Dict[str, float] = field(default_factory=lambda: {"sts": 0.5, "classifier": 0.5})
```

- **STS-only** (classifier=0): FAISS semantic search only, skips classifier training/loading
- **Dual-signal** (classifier>0): FAISS + neural classifier with weighted fusion

## Optional LLM Tag Router (GPT-5.2)

The runtime includes an optional LLM-based tag router used only as a secondary
override after dual-signal prediction. It does not generate answers; it selects
an existing tag or returns `unable_to_answer`.

Behavior:
- Enabled by default when `LLM_TAGGER_ENABLED` is unset.
- Auto-disabled if `OPENAI_API_KEY` is missing.
- Skipped during active form flows, consulate address handling, and some follow-ups.

Environment variables:
- `OPENAI_API_KEY`: Required to enable LLM tagger and GPT-based evaluation.
- `LLM_TAGGER_ENABLED`: Set to `1` to force-enable, `0` to disable.
- `LLM_TAGGER_MODEL`: Model name (default `gpt-5.2`).
- `LLM_TAGGER_REASONING_EFFORT`: `low|medium|high` (default `low`).
- `LLM_TAGGER_MAX_CANDIDATES`: Candidate tags passed to the router (default `30`).
- `LLM_TAGGER_MAX_TAGS`: Hard cap on tags in prompt (default `0` = unlimited).
- `LLM_TAGGER_MIN_CONFIDENCE`: Minimum dual-signal confidence to allow override (default `0`).
- `LLM_TAGGER_MAX_QUESTION_CHARS`: Truncate canonical examples to this length (default `0` = no truncation).
- `LLM_TAGGER_USE_FULL_PROMPT`: `1` to include all tags, `0` to use candidates only.
- `LLM_TAGGER_STRUCTURED_OUTPUT`: `1` to use JSON schema output (default `1`).

## Interactive Testing

```bash
python scripts/interactive_chat.py
```
