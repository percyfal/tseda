"""Tseda data model module.

Class definitions for data models underlying all data views in tseda.
The main data model is the tsbrowse.TSModel class which wraps a
tskit.TreeSequence loaded from a .tszip file. This model is treated as
immutable by the main application. Tseda adds two helper dataclasses to
deal with individuals and sample sets, Indivudals and SampleSets.
Instances of these classes are editable and can be used to filter the
data for visualization, e.g. by selecting individuals or sample sets,
or customization of sample set colors.

TODO:

- simplify haplotype_gnn function
- cache computations!
"""

import pathlib
from enum import Enum

import numpy as np
import pandas as pd
import tskit
import tszip
import zarr
from bokeh.palettes import Set3

from tseda import config
from tseda import metadata as metadata_module

from . import TSEDA_DATA_VERSION


class DataTypes(Enum):
    """Enum for getter method data types."""

    LIST = "list"
    DATAFRAME = "df"
    GEO_DATAFRAME = "gdf"


def palette(cmap=Set3[12], n=12, start=0, end=1):
    """Make a small colorblind-friendly palette."""
    import matplotlib

    linspace = np.linspace(start, end, n)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "customcmap", cmap
    )
    palette = cmap(linspace)
    hex_palette = [matplotlib.colors.rgb2hex(c) for c in palette]
    return hex_palette


@metadata_module.parse_population()
class SampleSet(tskit.Population):
    """A class to contain sample sets."""

    __slots__ = ["color", "predefined", "_name"]

    colormap = config.COLORS

    def __init__(self, population: tskit.Population):
        super().__init__(**population.asdict())
        self.predefined = False
        self.color = self.colormap[self.id % len(self.colormap)]


@metadata_module.parse_individual()
class Individual(tskit.Individual):
    """A class to handle individuals."""

    __slots__ = [
        "sample_set_id",
        "selected",
        "_name",
        "_longitude",
        "_latitude",
    ]

    def __init__(self, individual: tskit.Individual):
        super().__init__(**individual.asdict())
        self.selected = False
        self._population = individual.population
        self._time = individual.time
        self.sample_set_id = self.population

    # Override tskit.Individual population and time properties to be
    # immutable here
    @property
    def population(self) -> int:
        return self._population

    @property
    def time(self) -> float:
        return self._time

    @property
    def samples(self):
        """Return samples (nodes) associated with individual."""
        return self.nodes

    def toggle(self) -> None:
        """Toggle selection status."""
        self.selected = not self.selected

    def select(self) -> None:
        """Select individual."""
        self.selected = True

    def deselect(self) -> None:
        """Deselect individual."""
        self.selected = False


class TSModel:
    """
    A class to handle a tskit TreeSequence and associated data.
    """

    def __init__(self, tseda_path):
        tseda_path = pathlib.Path(tseda_path)
        root = zarr.open(zarr.ZipStore(tseda_path, mode="r"))
        if (
            "tseda" not in root.attrs
            or "data_version" not in root.attrs["tseda"]
        ):
            raise ValueError("File is not a tseda file, run tseda preprocess")
        if root.attrs["tseda"]["data_version"] != TSEDA_DATA_VERSION:
            raise ValueError(
                f"File {tseda_path} has version "
                f"{root.attrs['tseda']['data_version']}, "
                f"but this version of tseda expects version "
                f"{TSEDA_DATA_VERSION} rerun tseda preprocess"
            )
        self.ts = tszip.load(tseda_path)
        self.name = tseda_path.stem
        self.full_path = tseda_path
        ts_tables = self.ts.tables
        for table_name in [
            "edges",
            "mutations",
            "nodes",
            "sites",
            "individuals",
            "populations",
            "migrations",
            "provenances",
        ]:
            ts_table = getattr(ts_tables, table_name)
            # filter out ragged arrays with offset
            array_names = set(root[table_name].keys())
            ragged_array_names = {
                "_".join(name.split("_")[:-1])
                for name in array_names
                if "offset" in name
            }
            array_names -= {"metadata_schema"}
            array_names -= {f"{name}_offset" for name in ragged_array_names}
            arrays = {}
            for name in array_names:
                if hasattr(ts_table, name):
                    if name == "metadata":
                        packed_metadata = ts_table.metadata.tobytes()
                        offset = ts_table.metadata_offset
                        arrays[name] = [
                            str(
                                ts_table.metadata_schema.decode_row(
                                    packed_metadata[start:end]
                                )
                            )
                            for start, end in zip(offset[:-1], offset[1:])
                        ]
                    # It would be nice to just let tskit do this
                    # decoding, but that takes a long time especially
                    # for sites which objectify their mutations as you
                    # iterate.
                    elif (
                        name in ragged_array_names
                        and table_name != "provenances"
                    ):
                        packed_data = getattr(ts_table, name)
                        if name not in ["location", "parents"]:
                            packed_data = packed_data.tobytes()
                        offset = getattr(ts_table, f"{name}_offset")
                        arrays[name] = [
                            packed_data[start:end]
                            for start, end in zip(offset[:-1], offset[1:])
                        ]
                        if name not in ["location", "parents"]:
                            arrays[name] = [
                                row.decode() for row in arrays[name]
                            ]
                    elif name in ragged_array_names:
                        arrays[name] = [
                            getattr(row, name)
                            for row in getattr(self.ts, table_name)()
                        ]
                    else:
                        arrays[name] = getattr(ts_table, name)
                else:
                    arrays[name] = root[table_name][name][:]
            df = pd.DataFrame(arrays)
            df["id"] = df.index
            setattr(self, f"{table_name}_df", df)

        for table_name in ["trees"]:
            arrays = {
                name: root[table_name][name][:]
                for name in root[table_name].keys()
            }
            df = pd.DataFrame(arrays)
            df["id"] = df.index
            setattr(self, f"{table_name}_df", df)

    @property
    def file_uuid(self):
        return self.ts.file_uuid

    @property
    def is_calibrated(self):
        return self.ts.time_units != "uncalibrated"
