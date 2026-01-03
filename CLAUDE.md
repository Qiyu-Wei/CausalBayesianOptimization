# CLAUDE.md - Causal Bayesian Optimization

## Project Overview

This repository implements **Causal Bayesian Optimization (CBO)**, a principled optimization algorithm that combines causal inference with Bayesian optimization. Based on the research paper: http://proceedings.mlr.press/v108/aglietti20a/aglietti20a.pdf

The project demonstrates how causal models (using Pearl's do-calculus) can improve Bayesian Optimization when optimizing an objective by selecting which variables to intervene on, while having access to both observational and interventional data.

## Quick Start

```bash
# Run CBO experiment on ToyGraph
python runCBO.py --experiment ToyGraph --num_trials 40 --type_cost 1

# Run standard BO for comparison
python runBO.py --experiment ToyGraph --num_trials 40 --type_cost 1
```

## Directory Structure

```
CausalBayesianOptimization/
├── CBO.py                    # Main CBO algorithm implementation
├── BO.py                     # Non-causal BO baseline
├── runCBO.py                 # CLI script to run CBO experiments
├── runBO.py                  # CLI script to run BO experiments
├── README.md                 # Basic usage documentation
│
├── utils_functions/          # Core utility modules
│   ├── __init__.py           # Exports all utilities via star imports
│   ├── utils.py              # General helpers (dicts, GP fitting)
│   ├── BO_functions.py       # BO-specific helpers
│   ├── CBO_functions.py      # CBO-specific helpers (coverage, observation)
│   ├── compute_update_do_functions.py  # Do-calculus computation & caching
│   ├── cost_functions.py     # Cost model abstraction
│   ├── graph_functions.py    # Graph manipulation & intervention utilities
│   ├── causal_kernels.py     # Custom RBF kernel with causal variance
│   ├── causal_acquisition_functions.py  # Expected Improvement for CBO
│   ├── causal_optimizer.py   # Acquisition function optimization
│   └── save_functions.py     # Result persistence
│
├── graphs/                   # Causal graph implementations
│   ├── __init__.py           # Exports all graph classes
│   ├── graph.py              # Abstract base class (GraphStructure)
│   ├── ToyGraph.py           # Simple 3-variable example (X→Z→Y)
│   ├── ToyGraph_DoFunctions.py
│   ├── ToyGraph_CostFunctions.py
│   ├── CompleteGraph.py      # 7-variable synthetic example
│   ├── CompleteGraph_DoFunctions.py
│   ├── CompleteGraph_CostFunctions.py
│   ├── CoralGraph.py         # Real-world coral ecosystem dataset
│   ├── CoralGraph_DoFunctions.py
│   ├── CoralGraph_CostFunctions.py
│   ├── SimplifiedCoralGraph.py
│   ├── SimplifiedCoralGraph_DoFunctions.py
│   └── SimplifiedCoralGraph_CostFunctions.py
│
└── Data/                     # Pre-loaded datasets
    ├── ToyGraph/             # Observational & interventional data
    ├── CompleteGraph/
    ├── CoralGraph/
    └── SimplifiedCoralGraph/
```

## Core Components

### Main Algorithm Classes

| File | Class/Function | Purpose |
|------|----------------|---------|
| `CBO.py` | `CBO()` | Main Causal Bayesian Optimization algorithm |
| `BO.py` | `NonCausal_BO()` | Standard BO baseline (with optional causal prior) |

### Graph Structure Hierarchy

All graphs inherit from `GraphStructure` (in `graphs/graph.py`) which defines:

```python
class GraphStructure:
    @abstractmethod
    def define_SEM():       # Define structural equation model

    @abstractmethod
    def fit_all_models():   # Fit conditional distribution models

    @abstractmethod
    def refit_models():     # Update models with new observational data

    @abstractmethod
    def get_all_do():       # Return dictionary of causal effect functions
```

Each graph implementation includes three companion files:
- `{Graph}.py` - SEM definition and model fitting
- `{Graph}_DoFunctions.py` - Do-calculus computations for E[Y|do(X=x)]
- `{Graph}_CostFunctions.py` - Intervention cost structures

### Key Utility Modules

| Module | Key Functions | Purpose |
|--------|---------------|---------|
| `utils.py` | `get_interventional_dict()`, `fit_single_GP_model()` | General helpers |
| `CBO_functions.py` | `update_hull()`, `observe()`, `compute_coverage()` | CBO-specific logic |
| `causal_kernels.py` | `CausalRBF` class | GP kernel with causal variance adjustment |
| `causal_acquisition_functions.py` | `CausalExpectedImprovement` | Acquisition function |
| `graph_functions.py` | `Intervention_function()`, `intervene()` | Graph operations |
| `cost_functions.py` | `Cost` class | Cost-adjusted acquisition wrapper |

## Dependencies

The project uses these core libraries:

- **numpy** - Numerical computation
- **pandas** - Data manipulation (observational data stored as DataFrames)
- **scipy** - Scientific computing (convex hulls, optimization)
- **matplotlib/seaborn** - Visualization
- **GPy** - Gaussian Process modeling
- **emukit** - Bayesian optimization framework (GPyModelWrapper, acquisition optimization)

## Import Conventions

The codebase uses star imports for convenience:

```python
from utils_functions import *  # All utility modules
from graphs import *           # All graph classes
```

## Command-Line Arguments

### runCBO.py

```
--experiment              Graph type: ToyGraph, CompleteGraph, CoralGraph, SimplifiedCoralGraph
--initial_num_obs_samples Starting observational data size (default: 100)
--num_interventions       Initial interventional samples per set (default: 10)
--num_trials              Optimization iterations (default: 40)
--num_additional_observations  Samples per observation decision (default: 20)
--type_cost               Cost structure: 1=equal, 2=different, 3=different+variable, 4=equal+variable
--name_index              Random seed for data shuffling (default: 0)
--exploration_set         Intervention sets: MIS, POMIS, or BO
--task                    Optimization direction: min or max
```

### runBO.py

Similar to CBO but with `--exploration_set BO` (single intervention set).

## Algorithm Flow

### CBO Algorithm (simplified)

1. **Setup**: Load observational data, initialize graph, fit conditional models
2. **Initialize**: Load interventional data, define intervention functions
3. **Main Loop** (for each trial):
   - Compute observational coverage (convex hull ratio)
   - **Observe vs. Intervene Decision**: Based on coverage threshold
   - If **Observe**: Collect more observational data, refit models, update causal priors
   - If **Intervene**: Optimize acquisition for each intervention set, select best, evaluate target function
4. **Save**: Persist costs, best values, and timing to `Data/` folder

### Key Design Patterns

1. **Closure-based Caching**: Do-calculus functions use nested functions with dictionaries to cache expensive computations

2. **Cost Wrapper Pattern**: `Cost` class wraps acquisition functions to implement cost-sensitive optimization (Acquisition / cost)

3. **Model-agnostic Optimization**: Acquisition functions work with any model implementing `predict()` and `get_prediction_gradients()`

## Data File Formats

### Input Data (per graph)

| File | Format | Description |
|------|--------|-------------|
| `observations.pkl` | Pandas DataFrame | Observational samples (n_samples × n_variables) |
| `interventional_data.npy` | NumPy array | Interventional samples structured as [n_sets][n_vars, n_x, n_y] |
| `interventional_data_x_BO.npy` | NumPy array | Intervention X values for BO |
| `interventional_data_y_BO.npy` | NumPy array | Intervention Y values for BO |

### Output Data (saved to `Data/{experiment}/{cost_type}/{n_obs}/{n_interventions}/`)

| File | Description |
|------|-------------|
| `cost_*.npy` | Cumulative intervention costs |
| `best_x_*.npy` | Best intervention points found |
| `best_y_*.npy` | Best objective values |
| `global_opt_*.npy` | Global optimum trajectory |
| `observed_*.npy` | Number of observations vs. interventions |
| `total_time_*.npy` | Execution time |

## Adding a New Graph

To add a new causal graph:

1. **Create graph class** in `graphs/NewGraph.py`:
   - Inherit from `GraphStructure`
   - Implement `define_SEM()` with structural equations and noise
   - Implement `fit_all_models()` and `refit_models()` for GP fitting
   - Define `get_interventional_ranges()` for intervention bounds

2. **Create do-functions** in `graphs/NewGraph_DoFunctions.py`:
   - Implement `get_all_do_NewGraph()` returning dictionary of causal effect functions
   - Each function computes E[Y|do(X=x)] using do-calculus rules

3. **Create cost functions** in `graphs/NewGraph_CostFunctions.py`:
   - Define cost structures for different intervention types

4. **Prepare data** in `Data/NewGraph/`:
   - `observations.pkl` - Observational dataset
   - `interventional_data.npy` - Interventional samples

5. **Update imports** in `graphs/__init__.py`

## Known Issues & Considerations

1. **Deprecated time.clock()**: Uses `time.clock()` which is removed in Python 3.8+. Should use `time.perf_counter()`.

2. **GP Noise**: Fixed at `1e-10` (very small) - assumes data is trustworthy with minimal noise.

3. **No tests**: No unit tests or pytest configuration exists.

4. **No type hints**: Codebase lacks type annotations.

5. **Star imports**: Makes it harder to trace function origins; consider explicit imports for new code.

## Code Style Conventions

- **Naming**: snake_case for functions and variables, CamelCase for classes
- **No docstrings**: Functions generally lack docstrings; understand from context
- **Inline comments**: Sparse; algorithm steps sometimes commented
- **Data structures**: Heavy use of dictionaries and lists for tracking optimization state

## Development Workflow

1. **Understand the graph structure** you're working with (read the corresponding files in `graphs/`)
2. **Check data availability** in `Data/{GraphName}/`
3. **Run experiments** with `runCBO.py` or `runBO.py`
4. **Analyze results** from saved `.npy` files

## Useful Entry Points for Understanding

- Start with `ToyGraph.py` - simplest 3-variable example
- Read `CBO.py:CBO()` function - main algorithm loop
- Examine `causal_kernels.py:CausalRBF` - key innovation for causal-aware GPs
- Review `compute_update_do_functions.py` - how causal priors are computed

## Contact

For questions about the algorithm, contact the paper's first author (Virginia Aglietti) as noted in README.md.
