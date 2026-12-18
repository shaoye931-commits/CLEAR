<div align="center">

# CLEAR Experiment
### Multi-Agent Structured Diagnosis and Refinement

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Docker Enabled](https://img.shields.io/badge/Docker-Enabled-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Method: CLEAR](https://img.shields.io/badge/Method-CLEAR-6C63FF)](https://arxiv.org/abs/2412.21199)

</div>

---

**CLEAR** implements **Call-Level Evidence-Guided Attribution and Refinement** for self-invoking code generation. It is designed for programming tasks in which an extended function must explicitly invoke a required base function.

This repository includes the core implementation, two benchmark datasets and draft supplementary public tests. Baselines, ablation variants and experiment results are excluded.

## 1. Project Introduction

CLEAR combines dependency-guided generation, structural validation, call-level execution evidence, fault attribution, and constrained iterative refinement.

Its core features include:

- **🧩 Dependency-Guided Code Generation**

  Generates the base and extended functions from their specifications while preserving the required `extended -> base` dependency.

- **🔍 AST-Based Structural Validation**

  Uses Python AST analysis to verify syntax, required top-level function definitions, and the explicit dependency call.

- **📊 Call-Level Evidence Collection**

  Instruments the base function and records call IDs, arguments, keyword arguments, return values, exceptions, and completion status during public-test execution.

- **💡 Evidence-Guided Fault Attribution**

  Classifies failures as `BASE`, `CALL`, `EXT`, or `UNDETERMINED` by comparing function specifications with test feedback and recorded calls.

- **🔄 Constrained Refinement**

  Converts the diagnosis into explicit modification and preservation targets before requesting a refined candidate.

- **🔒 History and Freezing**

  Preserves historically supported functions unless later evidence requires them to change.

- **🔁 Context Reset**

  Uses summarized historical feedback and a fresh generation context for the final refinement opportunity.

- **🛡️ Sandbox Execution**

  Executes generated programs and tests inside an isolated Docker container with networking disabled and per-test time limits.

## 2. Approach

CLEAR employs a multi-stage iterative process to ensure quality in Assignment Code Generation:
![CLEAR Framework](fame.png)

## 3. Project Structure

```text
CLEAR/
|-- src/
|   |-- agents/              # Generation and diagnosis agents
|   |-- analysis/            # Contracts, AST checks, and call tracing
|   |-- experiments/         # Run records and local result persistence
|   |-- repair/              # Constraints and refinement prompts
|   |-- tests/               # Core unit tests
|   |-- config.py            # CLEAR protocol configuration
|   |-- data.py              # Dataset parsing and public/held-out split
|   |-- evaluation.py        # Final held-out evaluation
|   |-- llm.py               # OpenAI-compatible API client
|   |-- main.py              # Command-line entry point
|   |-- prepare.py           # Offline generation of supplementary public tests
|   `-- pipeline.py          # CLEAR Algorithm 1 workflow
|-- data/                    # Benchmarks and matching *.public.json files
|-- docker/
|   `-- Dockerfile           # Isolated Python execution image
|-- .env.example             # Environment variable template
|-- .gitignore
|-- README.md
`-- requirements.txt         # Standard-library-only runtime
```

## 4. Environment Setup

### 4.1 System Requirements

- Python 3.12+
- Docker
- Git

### 4.2 Installation

```bash
# 1. Clone the repository
git clone https://github.com/shaoye931-commits/CLEAR.git
cd CLEAR

# 2. Create and activate a virtual environment
python -m venv .venv

# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install -r requirements.txt

# 4. Build the sandbox image
docker build -t clear-sandbox:latest docker
```

### 4.3 Configuration

Copy `.env.example` to `.env` and provide an OpenAI-compatible endpoint:

```dotenv
CLEAR_API_KEY=
CLEAR_MODEL=your_model_id
CLEAR_API_ENDPOINT=https://example.com/v1/chat/completions
CLEAR_HUMANEVAL_PATH=data/humaneval_pro.json
CLEAR_MBPP_PATH=data/mbpp_pro.json
CLEAR_DOCKER_IMAGE=clear-sandbox:latest
```

All prompts sent to the model are written in English. API keys are read only from environment variables or the ignored local `.env` file.

### 4.4 Dataset Placement

The bundled CodeEval-Pro-compatible files are located at

```text
data/humaneval_pro.json
data/mbpp_pro.json
```

Alternative locations can be supplied through `CLEAR_HUMANEVAL_PATH` and `CLEAR_MBPP_PATH`.

## 5. Usage

### 5.1 Run the Core Tests

```bash
python -m unittest discover -s src/tests -v
```

### 5.2 Run the Local Mock Workflow

The mock workflow does not require a dataset, Docker, or an API key.

```bash
python -m src.main --mode mock
```

### 5.3 Inspect Datasets and Docker

```bash
python -m src.main --mode inspect
```

### 5.4 Prepare two public tests per task

Section 3.6 of the paper requires two fixed public tests for each task and human verification of every supplement. This implementation reserves at least one original test for final evaluation. It takes up to two unique original assertions in source order for feedback. Repeated assertions stay together in the held-out set. The original benchmark files remain unchanged.

| Dataset | Tasks needing review | Draft assertions | Public after review | Held out |
| --- | ---: | ---: | ---: | ---: |
| [HumanEval Pro](data/humaneval_pro.public.json) | 17 | 29 | 328 | 340 |
| [MBPP Pro](data/mbpp_pro.public.json) | 42 | 67 | 756 | 648 |

These are new model-generated drafts. The original manually verified suites from the paper were unavailable. Review each entry against the base and extended specifications, checking inputs, expected values and the intended function signature. Correct any errors and set `"reviewed": true` only after checking all assertions for that task. Keep this field false when editing an approved draft. Run `python -m src.main --mode inspect` again. Full runs require `pending_public_tests=0`. Individual tasks with two available public tests can run immediately.

Some prompts omit the extended declaration or end with a helper. The optional `signature` field supplies the extended interface. Names and arities were checked against benchmark call sites, with descriptive parameter names supplied where missing. For MBPP Pro 104 and 311 only the callable name and arity were extracted from the sole benchmark call. HumanEval Pro 41 still declares the same name for both functions and remains unresolved.

To generate a fresh draft for incomplete tasks, configure the model and endpoint in `.env` and run this optional offline preparation step before experiments.

```bash
python -m src.main --mode prepare --dataset humaneval \
  --model-kind open-weight --max-api-requests 40 --max-total-tokens 100000 --allow-api
```

The request contains only specifications, signatures and the number of missing cases. Preparation writes `<dataset>.draft.json` next to the dataset and leaves the active file untouched. After manual review, save the reviewed copy as `<dataset>.public.json`. Use the same dataset and reviewed file with `src.data.load_generation_dataset` across iterative methods. Run metadata records both file hashes. Generation and refinement receive only the public view. The evaluator uses the remaining original cases after the candidate is sealed.

### 5.5 Run One Task

```bash
python -m src.main --mode run \
  --dataset humaneval \
  --task-id 0 \
  --run-id clear-he-0 \
  --model YOUR_MODEL_ID \
  --model-kind open-weight \
  --api-endpoint https://example.com/v1/chat/completions \
  --max-api-requests 16 \
  --max-total-tokens 100000 \
  --allow-api
```

Omit `--task-id` to run the selected full dataset. Generated run records are written to `results/`, which is excluded from Git.

## 6. Notes

> [!IMPORTANT]
> **API key security:** never commit `.env` or API credentials. The repository includes only `.env.example` with empty placeholders.

> [!TIP]
> **Docker permissions:** on Linux, ensure the current user can run Docker commands without requiring an interactive password.

> [!WARNING]
> **Resource usage:** full-dataset runs can consume substantial API tokens. Always set `--max-api-requests` and `--max-total-tokens` according to your budget.

## 7. Contact

- Maintainer: Shao Ye
- Email: shaoye931@gmail.com
