# Load trusted Python plugins

[Model guide](../../docs/adding_models.md) · [Dataset guide](../../docs/adding_datasets.md)

Each plugin is an importable Python module with a zero-argument `register()`
function. Put registrations inside that function. Keep imports lightweight and
avoid allocating GPU memory in the hook. Install your package in the same
environment as AdaptiveIMI or add its parent directory to `PYTHONPATH`.

From the repository root, load both examples before CLI validation.

```bash
python -m adaptive_imi.benchmarks --plugin examples.plugins.dense_mistral \
  --plugin examples.plugins.exact_match --list-models --list-datasets
```

For automatic loading across commands, set a comma-separated module list.

```bash
export ADAPTIVE_IMI_PLUGINS=examples.plugins.dense_mistral,examples.plugins.exact_match
python -m adaptive_imi.benchmarks --list-models --list-datasets
unset ADAPTIVE_IMI_PLUGINS
```

Use the same flags with `--config run.json`. The CLI, benchmark runner and
`DataParallelLLM` read the environment. For ordinary Python generation call
`load_plugins()` before creating an `LLM` to consume the environment, or supply
module names directly.

```python
from adaptive_imi import load_plugins

if __name__ == "__main__":
    active = load_plugins("examples.plugins.dense_mistral", "examples.plugins.exact_match")
    print(active)
```

Environment modules load first. Activation lasts for the process lifetime.
Repeated names run once per process. Create a new process to switch plugin sets.
Load plugins before creating a pool. Spawned workers import the enabled modules
after selecting their GPU and before constructing the model. Keep pool creation
under the main guard. Use importable classes for objects passed across processes.

Plugins execute Python with your permissions. Enable only trusted modules.
The loader does not scan installed packages, run files named by a dataset or
import modules from a checkpoint's metadata. A config sidecar does not activate
plugins on replay. Record the module names and package versions separately.
The examples ship in the source checkout. A wheel installation can load your
own modules without the checkout.
