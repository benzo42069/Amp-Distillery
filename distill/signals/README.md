# Training and listening signals

The audio files that go here are not part of the source repository. Add them yourself.

| File | Used for | Required? |
|---|---|---|
| `T3K-sweep-v3.wav` | The default training signal (`input` in a recipe): the TONE3000 capture sweep v3, 48 kHz mono, about 190 s. The teachers are most accurate on the signal they were captured with. | Needed for the defaults. You can instead set `input` to any 48 kHz capture signal. |
| `listen/guitar-1.wav`, `listen/guitar-2.wav`, `listen/bass-1.wav`, `listen/bass-2.wav` | Built-in clips in the Listen menu: the A/B previews of each amp and the new model. | Optional. Missing clips are left out of the menu. |

Get the sweep from [TONE3000](https://www.tone3000.com), or train with NAM's own capture input
signal if your teachers were captured with it. Listening clips can be any dry guitar or bass DI
recordings (WAV, 44.1 to 192 kHz) that you have the rights to use.

The GPU worker image copies `distill/`, so for the hosted setup add the sweep here before you
build the image.
