# Changelog

## 0.3.0 — 2025-11
- Plugin-style metric registry (`@register("name")`)
- Chunked encode/decode for long clips — fixes OOM on 40s+ utterances
- CLI `arena report` subcommand
- R-D scatter and radar plots
- Config suites for EnCodec and DAC

## 0.2.0 — 2025-06
- Migrated to `pyproject.toml`
- MCD: use 25 ms / 10 ms analysis frame regardless of SR
- Added Mimi adapter
- LICENSE + CONTRIBUTING

## 0.1.0 — 2025-02
- First round of adapters (EnCodec, DAC, SpeechTokenizer)
- PESQ, STOI, MCD, WavLM speaker similarity
- Runner + YAML-based configs
- CLI: `arena run --config ...`
