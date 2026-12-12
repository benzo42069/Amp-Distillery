# Local changes to nam-rs

This folder is **nam-rs 0.3.0** ([OpenSauce/nam-rs](https://github.com/OpenSauce/nam-rs), MIT),
upstream commit `b8226ed728a074329a0c3e785ff18871bec49471`. `UPSTREAM.json` records the registry
checksum and the original file hashes. `LICENSE` and `NOTICE` are upstream's, unchanged.

Only `src/wavenet/conv.rs` differs at runtime. No model format, architecture, activation,
arithmetic order, sample rate or public API changes.

- **Planar ring buffer for the convolution history.** The interleaved per-sample history is
  stored planar per input lane, so each block's history moves with two contiguous copies instead
  of a per-element modulo and transpose. For `I` input lanes and ring length
  `L = (kernel - 1) * dilation + 1`, the mapping is `new[j * L + c] = old[c * I + j]`; the latest
  column index is unchanged. Blocks longer than the ring, `L = 1`, empty blocks and reset are
  handled. All storage is still allocated up front: no allocation, locks or I/O in processing.
- **Optional AVX2 kernel on x86_64.** CPU and OS support for AVX2 is detected once at
  construction; other CPUs and architectures use the portable loop, as do blocks under 64 frames
  and multi-input 1x1 reductions (where measurements showed no gain). Each vector holds eight
  independent output times, and the tap-then-input accumulation order is kept in every lane with
  separate multiply and add (no FMA, no horizontal reductions), so results match the portable
  path bit for bit.

A causal-convolution regression test is added in `conv.rs`. Parity against the reference NAM
implementation is covered by `tests/parity.rs` (tolerance 1e-5) and real-time safety by
`tests/rt_safety.rs`; run `cargo test --locked` here and in `../runner`.
