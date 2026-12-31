"""Tests for the command line interface."""

import gzip
import hashlib

import pytest
from click.testing import CliRunner

from tseda import __main__ as cli_module
from tseda import datasets

DATA = "tests/data/test.trees.tsdate.tseda"


class FakeSequence:
    """Stands in for a tree sequence: only its length is read."""

    sequence_length = 1000

    @staticmethod
    def populations():
        return []


class FakeModel:
    ts = FakeSequence()


@pytest.fixture
def served(monkeypatch):
    """Record the arguments of `pn.serve` instead of starting a server."""
    calls = []
    monkeypatch.setattr(cli_module, "TSModel", lambda path: FakeModel())
    monkeypatch.setattr(
        cli_module.pn, "serve", lambda *args, **kwargs: calls.append(kwargs)
    )
    return calls


@pytest.mark.parametrize(
    ("options", "show"),
    [([], False), (["--no-show"], False), (["--show"], True)],
)
def test_serve_opens_a_browser_only_when_asked(served, options, show):
    result = CliRunner().invoke(cli_module.cli, ["serve", DATA, *options])
    assert result.exit_code == 0, result.output
    assert served[0]["show"] is show


def test_example_downloads_the_data_set_and_prints_its_path(
    tmp_path, monkeypatch
):
    source = tmp_path / "source.tseda"
    source.write_bytes(b"stand-in")
    tiny = datasets.Dataset(
        name="monkeyflower",
        filename="example.tseda",
        url=source.as_uri(),
        sha256=hashlib.sha256(b"stand-in").hexdigest(),
        size=8,
        doi="10.0000/none",
        license="CC0",
        description="A test data set.",
    )
    monkeypatch.setitem(datasets.DATASETS, "monkeyflower", tiny)
    folder = tmp_path / "cache"
    result = CliRunner().invoke(
        cli_module.cli, ["example", "--directory", str(folder)]
    )
    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == str(folder / "example.tseda")
    assert "Downloading" in result.stderr
    assert "10.0000/none" in result.stderr
    again = CliRunner().invoke(cli_module.cli, ["example", "-d", str(folder)])
    assert "Downloading" not in again.stderr


def test_example_refuses_an_unknown_data_set():
    result = CliRunner().invoke(cli_module.cli, ["example", "nope"])
    assert result.exit_code != 0
    assert "monkeyflower" in result.output


GFF = (
    "##gff-version 3\n"
    "chr1\tx\tgene\t11\t50\t.\t+\t.\tID=g1;Name=geneA\n"
    "chr1\tx\tmRNA\t11\t50\t.\t+\t.\tID=t1\n"
    "chr2\tx\tgene\t1\t20\t.\t-\t.\tID=g2\n"
)


@pytest.fixture
def genes(tmp_path):
    path = tmp_path / "genes.gff"
    path.write_text(GFF)
    return str(path)


@pytest.fixture
def created(monkeypatch):
    """Run `serve` with a fake server and record what the session builds.

    The returned function runs the command; its `made` attribute holds the
    keyword arguments of each `create_app` call and `started` those of each
    server start.
    """
    made, started = [], []

    class Shown:
        def view(self):
            return "view"

    def create_app(*args, **kwargs):
        made.append(kwargs)
        return Shown()

    def serve(session, **kwargs):
        started.append(kwargs)
        session()

    monkeypatch.setattr(cli_module, "TSModel", lambda path: FakeModel())
    monkeypatch.setattr(cli_module.app, "create_app", create_app)
    monkeypatch.setattr(cli_module.pn, "serve", serve)

    def run(*options):
        return CliRunner().invoke(cli_module.cli, ["serve", DATA, *options])

    run.made = made
    run.started = started
    return run


def test_serve_gives_no_annotations_by_default(created):
    result = created()
    assert result.exit_code == 0, result.output
    assert created.made[0]["annotations"] is None


@pytest.mark.parametrize(
    ("options", "show_map"),
    [((), True), (("--map",), True), (("--no-map",), False)],
)
def test_serve_shows_the_map_unless_told_not_to(created, options, show_map):
    result = created(*options)
    assert result.exit_code == 0, result.output
    assert created.made[0]["show_map"] is show_map


def test_serve_reads_the_annotations_of_the_sequence(created, genes):
    result = created("--annotation", genes, "--sequence", "chr1")
    assert result.exit_code == 0, result.output
    table = created.made[0]["annotations"]
    assert table["name"].tolist() == ["geneA"]
    assert table["start"].tolist() == [10]
    assert table["end"].tolist() == [50]


def test_serve_shows_the_feature_type_that_is_asked_for(created, genes):
    result = created(
        "--annotation", genes, "--sequence", "chr1", "--feature", "mRNA"
    )
    assert result.exit_code == 0, result.output
    assert created.made[0]["annotations"]["name"].tolist() == ["t1"]


@pytest.mark.parametrize(
    "options", [["--annotation", "{genes}"], ["--sequence", "chr1"]]
)
def test_the_annotation_and_the_sequence_go_together(created, genes, options):
    options = [o.format(genes=genes) for o in options]
    result = created(*options)
    assert result.exit_code == 2
    assert "go together" in result.output
    assert created.started == []


def test_an_unknown_sequence_is_refused_before_the_server_starts(
    created, genes
):
    result = created("--annotation", genes, "--sequence", "nope")
    assert result.exit_code == 2
    assert "chr1" in result.output
    assert created.started == []


def test_nothing_to_show_is_refused(created, genes):
    result = created(
        "--annotation", genes, "--sequence", "chr2", "--feature", "exon"
    )
    assert result.exit_code == 2
    assert "no features to show" in result.output
    assert created.started == []


def test_an_unknown_annotation_format_is_refused(created, tmp_path):
    path = tmp_path / "genes.txt"
    path.write_text(GFF)
    result = created("--annotation", str(path), "--sequence", "chr1")
    assert result.exit_code == 2
    assert ".gff" in result.output
    assert created.started == []


@pytest.mark.parametrize("name", ["genes.gff.gz", "genes.bed.gz"])
def test_a_damaged_gzip_annotation_file_is_a_usage_error(
    created, tmp_path, name
):
    path = tmp_path / name
    path.write_bytes(b"this is not gzip data")
    result = created("--annotation", str(path), "--sequence", "chr1")
    assert result.exit_code == 2
    assert "cannot read" in result.output
    assert created.started == []


def test_a_truncated_gzip_annotation_file_is_a_usage_error(created, tmp_path):
    data = gzip.compress((GFF * 200).encode())
    path = tmp_path / "genes.gff.gz"
    path.write_bytes(data[: len(data) // 2])
    result = created("--annotation", str(path), "--sequence", "chr1")
    assert result.exit_code == 2
    assert "cannot read" in result.output
    assert created.started == []


def test_features_beyond_the_sequence_give_a_warning(created, tmp_path):
    path = tmp_path / "far.bed"
    path.write_text("chr1\t10\t20\nchr1\t5000\t6000\n")
    result = created("--annotation", str(path), "--sequence", "chr1")
    assert result.exit_code == 0, result.output
    assert "1 of 2 features end beyond" in result.output


BED = "chr1\t0\t400\nchr1\t500\t800\nchr2\t0\t10\n"


@pytest.fixture
def mask(tmp_path):
    path = tmp_path / "callable.bed"
    path.write_text(BED)
    return str(path)


def test_serve_gives_no_accessible_regions_by_default(created):
    result = created()
    assert result.exit_code == 0, result.output
    assert created.made[0]["accessible"] is None
    assert "Accessible" not in result.output


def test_serve_reads_the_accessible_regions_of_the_sequence(created, mask):
    result = created("--accessible", mask, "--sequence", "chr1")
    assert result.exit_code == 0, result.output
    table = created.made[0]["accessible"]
    assert table.columns.tolist() == ["start", "end"]
    assert table.values.tolist() == [[0, 400], [500, 800]]
    # 700 of the 1000 base pairs of the fake tree sequence.
    assert "Accessible: 70% of the 1,000 bp" in result.output


def test_a_compressed_bed_file_of_accessible_regions_is_read(
    created, tmp_path
):
    path = tmp_path / "callable.bed.gz"
    path.write_bytes(gzip.compress(BED.encode()))
    result = created("--accessible", str(path), "--sequence", "chr2")
    assert result.exit_code == 0, result.output
    assert created.made[0]["accessible"].values.tolist() == [[0, 10]]


def test_the_annotations_and_the_accessible_regions_can_be_given_together(
    created, genes, mask
):
    result = created(
        "--annotation",
        genes,
        "--accessible",
        mask,
        "--sequence",
        "chr1",
    )
    assert result.exit_code == 0, result.output
    assert created.made[0]["annotations"]["name"].tolist() == ["geneA"]
    assert len(created.made[0]["accessible"]) == 2


@pytest.mark.parametrize(
    "options", [["--accessible", "{mask}"], ["--sequence", "chr1"]]
)
def test_the_accessible_regions_and_the_sequence_go_together(
    created, mask, options
):
    options = [o.format(mask=mask) for o in options]
    result = created(*options)
    assert result.exit_code == 2
    assert "go together" in result.output
    assert created.started == []


def test_accessible_regions_that_cannot_be_read_are_a_usage_error(
    created, tmp_path
):
    other = tmp_path / "callable.txt"
    other.write_text(BED)
    result = created("--accessible", str(other), "--sequence", "chr1")
    assert result.exit_code == 2
    assert "cannot read" in result.output
    assert ".bed" in result.output
    damaged = tmp_path / "callable.bed.gz"
    damaged.write_bytes(b"this is not gzip data")
    result = created("--accessible", str(damaged), "--sequence", "chr1")
    assert result.exit_code == 2
    assert "cannot read" in result.output
    assert created.started == []


@pytest.mark.parametrize("option", ["--annotation", "--accessible"])
def test_a_gzip_file_with_damaged_data_is_a_usage_error(
    created, tmp_path, option
):
    # A valid header and damaged compressed data raise `zlib.error`.
    data = bytearray(gzip.compress(b"chr1\t0\t10\n" * 50))
    data[10] = 0x07
    path = tmp_path / "callable.bed.gz"
    path.write_bytes(bytes(data))
    result = created(option, str(path), "--sequence", "chr1")
    assert result.exit_code == 2
    assert "cannot read" in result.output
    assert created.started == []


def test_regions_of_length_zero_are_left_out(created, tmp_path):
    path = tmp_path / "callable.bed"
    path.write_text("chr1\t10\t10\nchr1\t20\t30\n")
    result = created("--accessible", str(path), "--sequence", "chr1")
    assert result.exit_code == 0, result.output
    assert created.made[0]["accessible"].values.tolist() == [[20, 30]]


def test_only_regions_of_length_zero_is_refused(created, tmp_path):
    path = tmp_path / "callable.bed"
    path.write_text("chr1\t10\t10\n")
    result = created("--accessible", str(path), "--sequence", "chr1")
    assert result.exit_code == 2
    assert "inside the tree sequence" in result.output
    assert created.started == []


def test_a_sequence_with_no_accessible_region_is_refused(created, mask):
    result = created("--accessible", mask, "--sequence", "nope")
    assert result.exit_code == 2
    assert "cannot read" in result.output
    assert created.started == []


def test_regions_beyond_the_sequence_are_cut_with_a_warning(created, tmp_path):
    path = tmp_path / "far.bed"
    path.write_text("chr1\t0\t500\nchr1\t900\t1500\nchr1\t2000\t3000\n")
    result = created("--accessible", str(path), "--sequence", "chr1")
    assert result.exit_code == 0, result.output
    assert "2 of 3 accessible regions end beyond" in result.output
    table = created.made[0]["accessible"]
    assert table.values.tolist() == [[0, 500], [900, 1000]]


def test_no_region_inside_the_sequence_is_refused(created, tmp_path):
    path = tmp_path / "far.bed"
    path.write_text("chr1\t5000\t6000\n")
    result = created("--accessible", str(path), "--sequence", "chr1")
    assert result.exit_code == 2
    assert "inside the tree sequence" in result.output
    assert created.started == []


def test_example_names_the_source_when_there_is_no_licence_or_doi(
    tmp_path, monkeypatch
):
    source = tmp_path / "source.gff"
    source.write_bytes(b"stand-in")
    tiny = datasets.Dataset(
        name="monkeyflower-genes",
        filename="genes.gff",
        url=source.as_uri(),
        sha256=hashlib.sha256(b"stand-in").hexdigest(),
        size=8,
        doi=None,
        license=None,
        description="A test annotation.",
        source="example.org",
    )
    monkeypatch.setitem(datasets.DATASETS, "monkeyflower-genes", tiny)
    result = CliRunner().invoke(
        cli_module.cli,
        ["example", "monkeyflower-genes", "-d", str(tmp_path / "cache")],
    )
    assert result.exit_code == 0, result.output
    assert "not stated here, see example.org" in result.stderr
    assert source.as_uri() in result.stderr
    assert "DOI" not in result.stderr


def test_a_file_with_equal_population_names_is_refused(created, monkeypatch):
    class Population:
        def __init__(self, number):
            self.id = number
            self.metadata = b'{"name": "same"}'

    monkeypatch.setattr(
        FakeSequence,
        "populations",
        staticmethod(lambda: [Population(0), Population(1)]),
    )
    result = created()
    assert result.exit_code == 2
    assert "different names" in result.output
    assert "'same'" in result.output
    assert created.started == []


@pytest.mark.parametrize(
    ("options", "configs"),
    [((), True), (("--config",), True), (("--no-config",), False)],
)
def test_serve_offers_configurations_unless_told_not_to(
    created, options, configs
):
    result = created(*options)
    assert result.exit_code == 0, result.output
    assert created.made[0]["configs"] is configs
