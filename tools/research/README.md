# Offline training and diagnostics

Use the [benchmark CLI](../../docs/evaluation.md) for task scores and throughput.
Run the following optional tools from the checkout with
`python -m tools.research.<command> --help`.

| Command | Purpose |
|---|---|
| `partition_data` | Prepare disjoint calibration records |
| `partition_train` | Learn a partition |
| `partition_constrained_train` | Search under partition constraints |
| `partition_multistart_train` | Search from multiple initial partitions |
| `partition_eval` | Evaluate partition candidates |
| `partition_checkpoint_eval` | Resume a partition evaluation |
| `partition_teacher_forced` | Compare candidates on fixed token trajectories |
| `quality_eval` | Inspect logits and sparse attention errors |

See the [training guide](../../examples/partition_tools/README.md) and
[resume instructions](../../examples/partition_tools/RESUME.md).
Keep the original code revision for an interrupted run. Checkpoints validate
source identity and can reject a changed checkout. Existing `examples.<command>`
imports and commands forward to the same implementations. The shared training
library remains in `examples/partition_tools`.
