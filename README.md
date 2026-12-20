# tseda

Tree Sequence Exploratory Data Analysis. Currently builds on code base
in [tsbrowse](https://github.com/tskit-dev/tsbrowse) and retains some
of the functionality. tseda adds functionality to view the spatial
distribution of population data and connect that information to the
genetic structure of the populations.

The input trees file must be tszipped and preprocessed into a
`tseda` file. Given a trees file `data.trees` the following
commands perform compression and preprocessing of the file

`tszip data.trees`
`python -m tseda preprocess data.trees.tsz`

to produce the output `data.trees.tseda`. To launch the web app run

`python -m tseda serve data.trees.tseda`

and open the address it prints (by default `http://localhost:8080`), or add
`--show` to open a browser window automatically.

<!-- markdownlint-disable MD033 -->

| <img src="./static/gnnpage.png" width="50%" alt="Screenshot of the GNN tab"> |
|:----------------------------------------------------------------------------:|
|                    Screenshot of the prototype GNN viewer                    |

<!-- markdownlint-enable MD033 -->

## Installation

tseda is currently in development. To install the latest dev version
from github, run

```{bash}
python -m pip install git+https://github.com/percyfal/tseda
```

## Example data

A larger example data set is hosted on Zenodo
([doi:10.5281/zenodo.25282768](https://doi.org/10.5281/zenodo.25282768)):
a dated tree sequence of linkage group 4 of 37 bush monkeyflowers
(*Diplacus*, formerly *Mimulus*; 74 haplotypes of 9 taxa, from the
public bioproject PRJNA549183), already in the `tseda` format. It is
114 MB and licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); please cite
the record when you use it. The workflow that made it is in
[vcarg](https://github.com/percyfal/vcarg).

The command `example` downloads the file once, checks it and keeps it in
a cache directory (`$TSEDA_DATA_DIR`, or `tseda` in your user cache; use
`--directory` to choose another). It prints the path of the file, so to
open the data set in the app run

```bash
python -m tseda serve "$(python -m tseda example)"
```

In Python, `tseda.datasets.fetch()` returns the same path. The record has
one version for now; new versions get new DOIs, which tseda pins, while
the concept DOI
[10.5281/zenodo.25282767](https://doi.org/10.5281/zenodo.25282767)
always points to the latest.

### Genes above the statistics

The statistics plots can show genes or regions in a track above the
curves, with the same x axis. Give `serve` a GFF3 (`.gff`, `.gff3`) or BED
(`.bed`) file, optionally compressed with gzip, and the name of the sequence
of the file that the tree sequence covers (the tree sequence does not name
it), for example `LG4`. For a GFF3 file the features of type `gene` are
shown; choose another type with `--feature`.

```bash
python -m tseda serve "$(python -m tseda example)" \
    --annotation genes.gff --sequence LG4
```

The gene annotation of the monkeyflower reference genome (Maurantiacus
v1.0, 34 MB, all 338 sequences) can be downloaded in the same way, from
[mimubase.org](http://mimubase.org/), with the checked download of
`example`. The licence of this annotation is not stated here: see
mimubase.org for the terms of use before you reuse it.

```bash
python -m tseda serve "$(python -m tseda example)" \
    --annotation "$(python -m tseda example monkeyflower-genes)" \
    --sequence LG4
```

In a notebook, give a table with the columns `start` and `end` (and
optionally `name`, `strand` and `note`) to the `annotations` of the plots
in `tseda.plots`; `tseda.compute.read_annotations` reads such a table from
a file.

## Features (WIP)

- sample set editor to customize sample set definitions, names and
  colors
- summary statistics (Fst, genealogical nearest neighbours (GNN))
  compared and averaged over sample sets
- genealogical nearest neighbour (GNN) analyses of samples
- plots of common summary statistics over sequence length (diversity,
  Tajimas_D, divergence, Fst), with genes or regions (GFF3, BED) above them
- marginal tree plots
- pairwise coalescence plots

## Tests

The package comes with test data files corresponding to an
uncompressed trees file (`test.trees`), a tszipped trees file
(`test.trees.tsz`), and two tseda files (`test.trees.tseda` and
time-calibrated `test.trees.tsdate.tseda`) residing in `tests/data`.
To try out the web app, load the file `tests/data/test.trees.tseda` as
described above.
