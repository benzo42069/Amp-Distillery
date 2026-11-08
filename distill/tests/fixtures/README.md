# distill test fixtures

Synthetic only. No amp captures live here (see the repo `.gitignore`).

| File | What it is |
| --- | --- |
| `upstream_a2_random.nam` | A **random-weight** A2 `SlimmableContainer` (A2-Lite, A2-Full) exported by the official NAM trainer (`neural-amp-modeler` @ `e680deaf`, seed 0). It has no dataset, so the export hook that rescales `head_scale` did not run (A2_SPEC.md §2). |
| `upstream_a2_input.f32` | Deterministic test signal, 12,288 samples, little-endian float32. |
| `upstream_a2_expected_{0,1}.f32` | The trainer's own torch output for submodel 0 (Lite) and 1 (Full) on that input, with zero pre-padding. |
| `make_upstream_a2_oracle.py` | Regenerates the four files above. It needs the trainer installed; see its docstring. |

`test_student_a2.py` uses these files, together with the NAM Core-oracled fixtures in
`qualification/pinned-core/tests/fixtures/`.
