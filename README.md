# Tifbridge · Review one gap at a time

An annotator can compare several candidate fills, keep one and leave its neighbors open. The original surface stays untouched. The output is another TIFXYZ mesh with a separate record of every accepted, deferred and rejected case.

![Synthetic example of keeping the first and third repairs](graphics/choice.svg)

## Try a synthetic case

Use Python 3.12, NumPy and Pillow. Tested locally with NumPy 2.3.5 and Pillow 13.0.0. No network access or sample data is required for the tests.

```sh
python3 -B -m unittest -v test_selection
```

The command-line test builds a plane with three gaps, exports only the first and third and verifies the missing middle region and every other coordinate. Other tests cover changed sources, invalid choices, existing destinations and altered case lists.

## Try your own data

Use a trusted, stable input directory containing only meta.json and three single-plane float32 TIFFs named x.tif, y.tif and z.tif. The format must be tifxyz with type seg, a two-component positive scale and no auxiliary channels. A missing vertex is a triple of −1 values. Measured coordinates require nonnegative x and y and positive z. Each plane is capped at five million elements.

1. Run `python3 -B tifbridge.py source preview` with a fresh output path.
2. Inspect the UUID directory in the viewer and review `preview/review.json`. Case boxes are zero-based row and column pairs with exclusive upper bounds. Compare with the original CT stack at several depths. Defer a gap if the sheet is ambiguous.
3. If cases 1 and 3 are eligible and you want to keep those two, run `python3 -B tifbridge.py source selected --review preview/review.json --only 1 3`. Substitute the actual case numbers. Keep the preview folder intact. The exporter checks the source hashes, case list, saved surface bytes and a fresh computation of the **entire** preview. The XYZ digest covers row-major little-endian float32 triples. Even a change to a deferred patch stops export. If a numeric library or version change alters the output, make and inspect a new preview.
4. Open the UUID directory inside `selected`. Selected cases have status `preview`. Unselected eligible cases are `deferred`. Geometrically rejected gaps cannot be selected. Both outputs are proposals requiring human verification.

The report is a consistency check. It cannot authenticate an operator or protect against someone replacing both the report and the surface. Use a new, empty destination name under an existing directory each time. Do not run from an untrusted or concurrently modified input.

## Method

The tool finds enclosed eight-connected components with bounding boxes no larger than 15 × 15 grid points. It requires two complete rings of known vertices and excludes neighboring missing regions from the stencil. It solves a discrete biharmonic system for missing XYZ positions. For entirely missing rectangles, the solution and a Coons patch carry equal weight. Known vertices stay fixed. Local spacing and orientation checks can reject a patch. A patch may still cross paper layers or intersect another part of a mesh.

## Evidence and limitations

In a local comparison against VC3D 4aedfb2 with full retention and inpainting, each method received the same local window and two measured rings. Distances refer to original tracked coordinates masked for the test. Both outputs were cast to float32. Each trial gets equal weight. A lower value means a smaller mean Euclidean distance to the hidden points, in voxels.

| Scroll | Trials | Mean error in voxels | VC3D | Lower error count |
|---|---:|---:|---:|---:|
| PHerc0814 | 57 | 1.390 | 1.948 | 49 |
| PHerc1447 | 57 | 1.152 | 1.184 | 33 |
| PHerc0009B | 57 | 1.560 | 2.056 | 43 |

![All 171 comparisons in matching mask order](graphics/paired.svg)

Open [comparison.html](comparison.html) locally for the interactive data by segment, including every loss. The first scroll supplied the hole shapes, reused on the other two scrolls. The trials share shapes and are not independent. On PHerc1447 segment 20250502185519, mean error increased by 7.81%. Across that scroll, weighting points equally reduces the improvement from 2.75% to 1.41%. Omitting segment 20250502182142 reverses the mean change to a 0.25% loss. The largest single loss on that scroll is global mask 56, local case 37 of source segment 20250926051122. Original tracked points are a geometric reference. They cannot validate the layer at an actual tear.

In three PHerc0814 segments, 93 enclosed gaps were found. Of those, 36 failed the size or neighborhood requirements before interpolation. Of the remaining 57, 48 yielded previews. Each was re-exported separately. All coordinates outside the chosen gap were bit-identical to the original. All nine rejected cases remained unavailable. The 2,988 inserted points are estimates. Local XY inspections showed clear disagreement in some places, including the first region at z = 1970. The tool makes no automatic claim about layer identity, ink or readability.

The three full previews also passed a native mesh conversion with all 689,678 original triangles retained. The converter referenced all 2,988 new points in 7,800 added triangles. That tests interoperability. The geometric comparison uses local windows, so results need not match running inpainting on a whole segment.

## Repeat the experiment

1. From this directory, run `python3 -B replay.py` to summarize the archived numbers in [plan.json](plan.json). This first command reads no scan data. Run `python3 -B figures.py new-figures` to regenerate both figures into a new directory.
2. Read the [source terms and attribution](https://scrollprize.org/data). If you may use the surfaces, obtain the four files under each of the nine listed prefixes. Each file URL is `base_url + prefix + filename`. Place files in `surfaces/<scroll>/<segment>/<filename>`. For example, the first metadata file belongs at `surfaces/PHerc0814/20250925182632/meta.json`. The script makes no network requests and checks all 36 SHA-256 digests. A different release or an extra channel will stop the run.
3. Run `python3 -B replay.py surfaces --choices`. This recomputes Tifbridge errors on all 171 windows and individually exercises every accepted or rejected choice. VC3D values still come from the archive in this mode.
4. To recompute **both** methods, use `python3 -B replay.py surfaces --choices --vc3d /path/to/vc_tifxyz2obj` with a trusted copy of the [tested macOS arm64 release](https://github.com/ScrollPrize/villa/releases/download/vc3d-archive-latest-487438988/VC3D-4aedfb2-2026-12-17-macos-arm64.zip). The binary must match the digest in `vc3d_check.py`. On this build the executable is in `VC3D.app/Contents/MacOS/`. Keep the surrounding app intact. Other builds are untested. The converter runs in temporary directories on a local copy. The full-surface checks can use substantial memory.

Each mask is reconstructed from the source box and its two measured rings. Each trial's `yx` marks the upper-left corner of a complete window including both rings. No two target windows on the same mesh overlap. The 57 shapes come from PHerc0814. The other two scrolls reuse them in the order listed, cycling across three segments with frozen locations. The check fails on a skipped case, changed footprint, missing coordinate or absolute error difference above 0.00001 voxel. The reference uses `--keep=100 --inpaint` for masked controls and `--keep=100 --no-inpaint` for native conversion. The archive lists every window to avoid relying on a random number generator.

## Credits

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge - CT Scans of Herculaneum Papyri*. Vesuvius Challenge. [Data formats, attribution and licensing](https://scrollprize.org/data), [public data index](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/index.html), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

The comparison used transformed TIFXYZ surfaces from PHerc0814, PHerc1447 and PHerc0009B. This package includes file identifiers, digests, experimental locations and derived errors. Original meshes, scans and software binaries are excluded. Data rights remain with their respective providers. The baseline used the [VC3D converter](https://github.com/ScrollPrize/villa/releases/tag/vc3d-archive-latest-487438988).

The original software and synthetic examples are released under the [MIT License](LICENSE). The software license does not grant rights to the datasets or VC3D. The data sources retain their separate terms.
