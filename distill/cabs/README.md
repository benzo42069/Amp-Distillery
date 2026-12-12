# Stock cab IRs

Optional speaker-cab impulse responses that every signed-in user can play the Listen previews
through. They are not part of the source repository.

`distill/validate.py` (`STOCK_CABS`) offers these two names, and only those whose files are
present here:

| File | Shown as |
|---|---|
| `mesa-v30-4x12.wav` | Mesa 4x12 V30 |
| `ampeg-svt-8x10.wav` | Ampeg SVT 8x10 (bass) |

Use IRs you have the rights to share, and change the list in `validate.py` to match your own
files. Each must be a short WAV within the limits for uploaded cabs (`check_cab`: at most 3 s and 4 MB).
They are served only to play, never as public downloads, and the GPU worker image leaves them out
(`.dockerignore`).
