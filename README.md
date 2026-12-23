<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/bharal_lockup_horizontal_dark_transparent.svg">
  <img alt="bharal" src="docs/bharal_lockup_horizontal_light_transparent.svg" width="420">
</picture>
</p>

# bharal

A program for reviewing and correcting the redshifts of slit-mask spectra (LDSS3, IMACS).

## Status

bharal is pre-release software (version 0.x). Interfaces may change between versions. It has been run on macOS only.

## What it does

- Finds redshifts for a whole mask automatically, with a class, a probability and a quality flag for every object.
- Lists the candidate redshifts of every object with their probabilities, and draws the best-fit model of each over the
  1D spectrum, with the 2D spectrum above it.
- Takes one key to confirm a redshift, or to put another candidate on the object.
- Fits redshifts by hand: mask pixels, fit galaxy, star, quasar or high-z templates, or name the line under the mouse.
- Compares an existing review with the automatic redshifts and lists the objects where they differ.
- Opens and saves the files of the [redshifting](https://github.com/sdjohnson-astro/redshifting) GUI, and keeps its keys.

The automatic redshifts come from an engine in [bharal/zauto_bundle](bharal/zauto_bundle/README.md): template fits, neural
networks and a ranker, trained on human-reviewed LDSS3 and IMACS spectra. It runs on an ordinary computer, without a GPU, in about
half a minute for a mask of 143 objects on a laptop. A person confirms every redshift: the program never sets a quality by itself.

## Installation

Python 3.10 or newer, in an environment of its own:

```bash
git clone https://github.com/mishra-n/bharal.git
cd bharal
pip install ".[engine]"
```

The download is about 110 MB, most of it the engine's networks and templates. `pip install .` leaves out PyTorch and the other
packages the engine needs: enough to fit by hand, and to review masks whose automatic redshifts were made elsewhere.

## Quick start

From the folder that holds `MASKNAME/` (reduced CarPy files), `MASKNAME_spec1D/`, or both:

```bash
bharal -m MASKNAME
```

`MASKNAME_spec1D/` is made if it is not there.

| Key | |
|---|---|
| `R` | automatic redshifts for the whole mask; never sets a quality |
| `Space` | confirm the first candidate with its automatic flag, and go on |
| `↑` `↓` | look at another candidate |
| `A` `S` `D` `F` | quality: secure, single line, no redshift, bad data |
| `m` `u` | mask, unmask: press at both ends of the range |
| `r` `l` | fit all redshifts, fit near this one |
| `n` `b` | next, previous object |
| `?` | all keys |

Every button shows its key. Every change is saved at once, and Edit > Undo takes it back.

For a mask that already has a review, `R` changes none of it. "Yours and automatic differ" above the list then shows the
objects with another quality, another class, or redshifts more than 200 km/s apart.

## Files

- `MASKNAME_objects.fits` keeps its columns; `quality_auto`, `p_correct`, `z_source` and `reviewed` are added at the end.
- Before the first save it is copied to `MASKNAME_objects_bkp.fits` (each session) and `MASKNAME_objects_first_bkp.fits` (once).
- Automatic redshifts are read from `MASKNAME_zauto.csv` and `MASKNAME_zauto_models.fits` in `MASKNAME_spec1D/`.

## Tests

`pip install ".[test]"`, then `python -m pytest`. Tests that need a real mask are skipped if there is none in `test_masks/`.

## Acknowledgements

The file formats, keys and PCA fit follow [redshifting](https://github.com/sdjohnson-astro/redshifting) by Sean Johnson, and its
templates and line list are included ([LICENSE_redshifting](LICENSE_redshifting)). The engine also uses the
[redrock templates](https://github.com/desihub/redrock-templates) of the DESI project
([licence](bharal/zauto_bundle/LICENSE_redrock_templates.md)). The font is New Computer Modern
([LICENSE_NewCM.txt](bharal/data/LICENSE_NewCM.txt)).
