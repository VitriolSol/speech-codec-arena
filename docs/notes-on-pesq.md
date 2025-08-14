# A few notes on PESQ in this arena

PESQ is not as standardized as people pretend. If you're comparing numbers
across papers, these details matter:

## Wideband vs narrowband

We use PESQ-WB (16 kHz) everywhere. The ITU-T P.862.2 recommendation returns
MOS-LQO in roughly `[1.04, 4.64]`. We *never* report NB PESQ here — too many
papers conflate the two.

## Resampling

Most codecs operate at 24k or 44.1k. PESQ needs 16k. We use the `torchaudio`
polyphase resampler (default Kaiser filter). Anecdotally this introduces
differences on the order of 0.02 MOS relative to `librosa` or `sox`. Fine
for ranking, careful if you're chasing a specific absolute number.

## Level

PESQ is fairly sensitive to level mismatch between reference and degraded
signals. We RMS-normalize both to -23 dBFS-ish *after* the codec round-trip.
The original EnCodec paper doesn't normalize; this alone tends to pull their
PESQ numbers up by ~0.05-0.1.

## What PESQ does *not* capture

- F0 discontinuities from low-bitrate codecs
- Semantic drift (the codec reconstructs a different word — rare but real)
- Long-range prosody quality

For those, use `speaker_sim` + a listening test.
