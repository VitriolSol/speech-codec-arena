# Contributing

Thanks for thinking of contributing. This is a small personal project, but
PRs are welcome — especially new codec adapters and metric implementations.

## Adding a codec

1. Drop a file under `src/arena/adapters/<name>.py` that subclasses
   `CodecAdapter` and fills in `info: CodecInfo`.
2. Register it in `cli._build_codec`.
3. Add a config under `configs/models/<name>_suite.yaml` so others can run it.
4. Open a PR — please include one numeric result so I know the adapter wasn't
   only syntactically valid.

## Adding a metric

Use the `@register(...)` decorator from `arena.metrics.registry`. No need
to touch the CLI; the registry is looked up at config time.

## Style

- `ruff check .` before pushing
- `pytest tests/` for at least the non-codec tests
- Please don't introduce heavy new dependencies — the base install should
  stay CPU-only-friendly

## What I probably won't merge

- Subjective MOS predictors that need proprietary models
- Adapters for codecs without a permissive license for the weights
- Rewrites to swap out the yaml loader for hydra / omegaconf
