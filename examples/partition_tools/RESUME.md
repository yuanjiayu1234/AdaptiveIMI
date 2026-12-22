# Resume an offline partition evaluation

Run `python -m examples.partition_checkpoint_eval --help` to see the arguments.
For the first run, omit `--resume`. After an interruption, repeat the command
with the same output directory and add `--resume`. Keep the model weights,
tokenizer, dataset, partition, code and evaluation settings fixed. Use a fresh
directory if any input changes. An interrupted unit is computed again.
