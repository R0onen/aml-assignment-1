## Interpretation of the actual errors

**General caution (18) → Pedestrians (27): 28 errors; ten are shown.** Both classes
share a red triangular warning border. Their central symbols, an exclamation mark
and a walking person, carry the discriminating detail. Most displayed examples
are very dark, and the central mark has little contrast at 32 x 32 resolution.
The brighter examples at test indices 2069 and 3643 are still blurred and fail,
so low brightness alone cannot explain the confusion. The images support a
combination of poor symbol detail and similarity of the outer shape; they do
not establish which pixels the network actually used.

**Bumpy road (22) → Road work (25): 18 errors; ten are shown.** These classes also
share the triangular warning layout. In the displayed images the dark bumps
merge into a small, broad shape near the bottom of the white interior. The road-work
pictogram also contains dark detail in that area. Pixelation, blur, variable lighting
and surrounding visual clutter make the internal symbols harder to distinguish.
The repeated failures across similar views suggest that the model has not learned
a sufficiently robust distinction between these pictograms.

**Rarity is only part of the difficulty.** The fixed five weakest unweighted test
classes are 27, 41, 22, 18 and 21. Only class 27 belongs to the selected five-rarest
set. This cutoff needs care: class 41 has 150 training images, tying the last rare
classes, and ties are resolved by class ID. Class 18 has 660 training images yet
remains weak, while classes 0, 19 and 37 have only 120 each and achieve perfect
unweighted test recall. Visual ambiguity and acquisition conditions matter as
well as frequency.

Reweighting changes final-test balanced accuracy from 95.63% to 95.73%. It raises
class 41 recall from 63.33% to 100%, but pedestrian recall falls from 51.67% to 50%
and some other weak-class recalls decline. It is a tradeoff, not a uniform
improvement. These comparisons use the two frozen individual CNNs; the selected
best predictor averages their probabilities over five fixed translations.
