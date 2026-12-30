# Speed-ups for Linux, together in one branch

Merged on 30 December 2026 on top of `main` ae1902fd. The whole test run of the Linux checks passes on this combination as far as `main` does on the same machine: 466 tests, the 37 that fail there fail on `main` as well. It ran on llvmpipe, without a graphics card.

## Already in `main`

Offered before and taken in, so not new here: each turn spread over a limb worked out once, only the last poses remembered, laying out posed sculptures with less repeated work, doing once what every pose did again, walking the way behind a hanging thing once, keeping the body still between poses close together, keeping the search trees of cloth between steps.

## New here, always on

- **Missing moments of hanging things are asked from the crew at once** (#76). Against `main`, i9 desktop: nothing for one walker, later looks back 2 to 20 % faster with 12 walkers, about 15 % with 40. The same bones to the last bit.
- **Lids are looked for among faces** rather than all their points (#85). One search 87–116 ms before, 20–33 ms after (heads with 250–290 thousand faces near the eyes, four efficiency cores). Same pictures. The time of a whole frame on plain `main` was not measured.

## New here, only when asked

- **`ASHEN_THREE_POSES=1`** (#84): a shutter of 16 or more subframes is posed nine times and the card fills in the rest (OpenGL 4.3). Time with it against without: .64 to .85 on llvmpipe, .78 on an RTX 4090 at 1080p (three frames, a machine with other work). A frame it refuses costs roughly a third more. The kept poses stay on the card, at most `ASHEN_THREE_POSES_MIB` (2048 unless set) and no more than the card says is free; a frame that would need more is posed in full. A flash or blink shorter than an eighth of the shutter can be lost. The pictures differ a little: see the pull request.
- **Cloth: `step(sleep=)` and `hold`** (#81). A settled hanging sheet of 3,600 particles: 6.2 ms a frame to 0.1 ms; kept apart from itself 143 ms to 0.2 ms. `hold` is no speed-up (6.2 to 6.9 ms), it is a soft pin.
- **Hair, faces and large parts bent on the card** (OpenGL 4.3):
  - `ASHEN_CARD_HAIR=1` for hair
  - `ASHEN_CARD_FACES=1` for large parts with faces, from `ASHEN_CARD_FROM` points (2 million unless set)
  - `ASHEN_CARD_SHAPES=1` to add shapes such as a smile there too
  - `ASHEN_CARD_SKIN=1` with `ASHEN_CARD_FACES=1` for large skin
  - `ASHEN_CARD_KEEP` MiB of parts at rest kept on the card (2048 unless set)

  This is where the largest gain was seen, but the times are from an older `main` that has become faster since, so none are given here. The pictures differ from the usual way only in the last bits of the numbers.

Where `ASHEN_THREE_POSES` and the card meet, a frame whose parts the card bends is posed in full.

## Not verified

- This combination on a graphics card. The parts were tried on an RTX 4090 before they were put together and moved to today's `main`.
- AMD and Intel cards, ARM, Windows, a Mac.
- Times with all of it switched on at once.
