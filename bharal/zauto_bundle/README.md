# The redshift engine

Automatic redshifts for slit spectra. bharal runs it when you press `R`; it can also be run alone:

```bash
export ZAUTO_HOME=$(pwd)          # this folder
python zauto/scripts/zauto_run.py MASKNAME_spec1D --frames MASKNAME --out MASKNAME_spec1D
```

It writes `MASKNAME_zauto.csv` (redshift, class, probability, quality flag and up to five candidates for every object) and
`MASKNAME_zauto_models.fits` (their best-fit models). `--frames` is the reduced mask with its 2D spectra; it can be left out.

The networks and rankers were trained on human-reviewed LDSS3 and IMACS (150 l/mm and 200 l/mm) spectra, mostly galaxies at z < 1.5.
Quasars and higher redshifts are less reliable.

## Another instrument

Copy a file of `zauto/configs/instruments/`, change it, and give it with `--instrument my_setup.yaml`. The probabilities then come from
a model for instruments the engine has not seen. After you have reviewed a mask, the engine can learn from it:

```bash
python zauto/scripts/zauto_learn.py MASK1_spec1D --out learned_my_setup
python zauto/scripts/zauto_run.py MASK2_spec1D --instrument my_setup.yaml --learned learned_my_setup --out MASK2_spec1D
```

## Origin of the templates

- `templates_redrock/`: [redrock-templates](https://github.com/desihub/redrock-templates) of the DESI project, unchanged
  ([BSD 3-Clause](LICENSE_redrock_templates.md)).
- `eigenspectra/`: from [redshifting](https://github.com/sdjohnson-astro/redshifting) (public domain).
