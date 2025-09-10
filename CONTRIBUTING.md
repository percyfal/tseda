# Contributor guide

Thank you for your interest in improving this project. This project is
open-source under the [MIT license] and welcomes contributions in the
form of bug reports, feature requests, and pull requests.

Here is a list of important resources for contributors:

- [Source Code]
- [Issue Tracker]

[mit license]: https://opensource.org/licenses/MIT
[source code]: https://github.com/percyfal/tseda
[issue tracker]: https://github.com/percyfal/tseda/issues

## Development environment

Project and package management is done using [pixi]. For a quick
introduction to pixi projects, see [Making a pixi project] at the
documentation pages.

Use pixi to add and remove dependencies from the project manifest file
`pyproject.toml`. Development packages are added to the `dev` feature
by applying the `--feature` flag:

    pixi add package
    pixi add --feature dev dev-package
    pixi remove package
    pixi remove dev-package --dev

After modifying dependencies, make sure to run `pixi update` to update
the virtual environments.

[pixi]: https://pixi.sh
[Making a pixi project]: https://pixi.sh/latest/first_project/#making-a-pixi-project

## Virtual environments

pixi sets up virtual [environments] in `.pixi`. You can activate an
environment by running `pixi shell`, which by default is the `default`
environment. To activate the development environment, run `pixi shell
-e dev`.

[environments]: https://pixi.sh/latest/workspace/environment/

## Linting and testing workflow with pixi tasks

The project manifest file defines [tasks] for Python code formatting,
linting, and more. A tast is invoked with `pixi run`. To list
available tasks run `pixi task list`.

[tasks]: https://pixi.sh/latest/workspace/advanced_tasks/

### Linting

The linting steps can be run separately

    pixi run ruff-format
    pixi run toml-format

or you the entire lint toolchain with

    pixi run lint

for staged files and

    pixi run lintall

to lint *all* files in the repo.

### Tests

The `test` task will run `pytest -v -s`

    pixi run test

## Development with small test data set

Development is facilitated by loading the small data set that is
provided and reloading upon code changes:

    # Runs python -m tseda serve tests/data/test.trees.tseda
    pixi run serve

The test data is a modified simulation of the [out of Africa]
demographic model (stdpopsim model `OutOfAfrica_3G09`), amended with
three outgroup species. The geolocations are dummy locations meant to
reflect typical metadata.

[out of africa]: https://github.com/popsim-consortium/stdpopsim/blob/main/stdpopsim/catalog/HomSap/demographic_models.py

## Monitoring resource usage and user behaviour

The `--admin` option will activate the `/admin` panel and can be
accessed with the `admin` task:

    # Runs python -m tseda serve tests/data/test.trees.tseda --admin
    pixi run admin

If the project is served locally on port 5006, the `/admin` endpoint
would be available at <http://localhost:5006/admin>. See [admin] for
more information.

[admin]: https://panel.holoviz.org/how_to/profiling/admin.html

## Serving the application in development mode

For interactive development, you can serve the app in development mode
with `panel serve`, which is accessible by the `dev` task:

    # Runs panel serve src/tseda --dev --show --args tests/data/test.trees
    pixi run dev

## Adding a new application page

Adding a new application page boils down to adding a new module to
`vpages` and registering that module in `vpages.__init__`.

Assuming your new page is called `MyAnalysis`, start by adding a file
named file `myanalysis.py` to `vpages`. At the very minimum, the file
should contain a class called `MyAnalysisPage` with the following
template:

<!-- markdownlint-disable MD046 -->

```python
import panel as pn

from .core import View


class MyAnalysisPage(View):
    key = "myanalysis"
    title = "My Analysis"

    def __panel__(self):
        return pn.Column()
```

<!-- markdownlint-enable MD046 -->

In `vpages.__init__.py` add `myanalysis` to the first `import`
statement, and append `myanalysis.MyAnalysisPage` to the `PAGES` list.
This barebones example should produce a new tab in the application.

## Adding a plot to the application page

To add a plot, you should add classes that consume the datastore
object and generate views of the data. The following example shows how
to add a plot of nucleotide diversity.

First we create a new `View`-derived class `NucDivPlot`. The
conversion of data requires some additional imports. The class defines
a `param` object for window size, which will show up as an input box
widget in the `sidebar()` function. The `__panel__()` function sets up
the actual plot.

<!-- markdownlint-disable MD046 -->

```python
import numpy as np
import pandas as pd
import hvplot.pandas
import param

from .core import make_windows
from tseda import config

class NucDivPlot(View):
    window_size = param.Integer(
        default=10000, bounds=(1, None), doc="Size of window"
    )

    @param.depends("window_size")
    def __panel__(self):
        windows = make_windows(self.window_size, self.datastore.tsm.ts.sequence_length)
        data = pd.DataFrame(self.datastore.tsm.ts.diversity(windows=windows))
        data.columns = ["pi"]
        return pn.panel(data.hvplot.line(y="pi"))

    def sidebar(self):
        return pn.Card(
            self.param.window_size,
            collapsed=True,
            title="Nucleotide diversity plotting options",
            header_background=config.SIDEBAR_BACKGROUND,
            active_header_background=config.SIDEBAR_BACKGROUND,
            styles=config.VCARD_STYLE,
        )
```

<!-- markdownlint-enable MD046 -->

Then we modify the `MyAnalysisPage` class as follows:

<!-- markdownlint-disable MD046 -->

```{python}
class MyAnalysisPage(View):
    key = "myanalysis"
    title = "My Analysis"
    nucdiv = param.ClassSelector(class_=NucDivPlot)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.nucdiv = NucDivPlot(datastore=self.datastore)

    def __panel__(self):
        return pn.Column(self.nucdiv)

    def sidebar(self):
        return pn.Column(self.nucdiv.sidebar)
```

<!-- markdownlint-enable MD046 -->

Reload the app and hopefully you will see an added plot and sidebar.

For a more detailed example, see one of the actual modules, e.g.,
`tseda.vpages.stats`.
