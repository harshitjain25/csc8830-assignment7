# Part 3 verification

The project contained no real room video. All measurements in
[synthetic_browser_validation](synthetic_browser_validation/measurements.json)
come from a generated test fixture with known dimensions. No physical room
dimension was recorded.

| Synthetic quantity | Ground truth | Recovered in the browser |
| --- | ---: | ---: |
| Floor length | 420 cm | 420.0 cm |
| Floor width | 275 cm | 275.0 cm |
| Floor area | 11.55 m² | 11.55 m² |
| Independent wall height | 245 cm | 245.0 cm |
| Rectangular volume | 28.2975 m³ | 28.2975 m³ before display rounding |

Automated tests encoded and decoded MP4 and MOV clips, extracted indexed
frames, and compared the tracked plane against a known interframe transform.
They also checked a false reference match under RANSAC, a separate wall
projection, malformed coordinates, a corrupt video, textureless tracking,
a projective horizon and volume gating. The full suite passed eight tests,
including four existing Part 1 tests.

The browser smoke test uploaded a synthetic MP4, entered both planes' pixel
and physical reference coordinates, displayed the independent measurements
and saved both annotated PNGs with the JSON record. See the
[floor annotation](synthetic_browser_validation/floor_annotated.png) and
[wall annotation](synthetic_browser_validation/wall_annotated.png).

The remaining validation is measurement of a real room against independently
measured length, width and height. Codec support, lens distortion, texture,
coplanarity, visibility and motion can affect results on actual footage.
