"""Tests for tseda.compute.annotations, on tiny synthetic files."""

import gzip

import numpy as np
import pandas as pd
import pytest

from tseda.compute import assign_lanes, read_annotations
from tseda.compute.annotations import COLUMNS

GFF = (
    "##gff-version 3\n"
    "chr1\tmaker\tgene\t101\t200\t.\t+\t.\tID=g1;Name=alpha;Note=A%20note\n"
    "chr1\tmaker\tmRNA\t101\t200\t.\t+\t.\tID=g1-RA;Parent=g1\n"
    "chr1\tmaker\texon\t101\t150\t.\t+\t.\tID=g1-RA:exon:1;Parent=g1-RA\n"
    "chr2\tmaker\tgene\t11\t20\t.\t-\t.\tID=g3;Name=gamma\n"
    "chr1\tmaker\tgene\t1\t50\t.\t-\t.\tID=g2\n"
    "##FASTA\n"
    ">chr1\n"
    "ACGT\n"
)

BED = (
    "track name=regions\n"
    "browser position chr1:1-300\n"
    "# a comment\n"
    "chr1\t300\t400\tregionB\t0\t-\n"
    "chr1\t10\t20\n"
    "chr2\t5\t6\tother\n"
)


@pytest.fixture
def gff(tmp_path):
    path = tmp_path / "genes.gff3"
    path.write_text(GFF)
    return path


@pytest.fixture
def bed(tmp_path):
    path = tmp_path / "regions.bed"
    path.write_text(BED)
    return path


def test_the_table_has_the_documented_columns(gff):
    table = read_annotations(gff, "chr1")
    assert table.columns.tolist() == COLUMNS
    assert table.start.dtype == np.int64
    assert table.end.dtype == np.int64


def test_gff_coordinates_count_from_zero_and_exclude_the_end(gff):
    table = read_annotations(gff, "chr1")
    alpha = table[table.name == "alpha"].iloc[0]
    # GFF3 101..200 (1-based, inclusive) is [100, 200) in tskit positions.
    assert (alpha.start, alpha.end) == (100, 200)
    assert alpha.end - alpha.start == 100


def test_gff_keeps_only_the_wanted_feature_on_the_sequence(gff):
    table = read_annotations(gff, "chr1")
    assert table.name.tolist() == ["g2", "alpha"]
    exons = read_annotations(gff, "chr1", feature="exon")
    assert exons.name.tolist() == ["g1-RA:exon:1"]


def test_the_features_are_sorted_by_start(gff):
    assert read_annotations(gff, "chr1").start.tolist() == [0, 100]


def test_gff_name_note_and_strand(gff):
    table = read_annotations(gff, "chr1").set_index("name")
    assert table.loc["alpha", "note"] == "A note"  # percent-decoded
    assert table.loc["alpha", "strand"] == "+"
    assert table.loc["g2", "strand"] == "-"
    assert table.loc["g2", "note"] == ""  # no Note; the name is the ID


def test_text_after_the_fasta_marker_is_ignored(gff):
    assert read_annotations(gff, "chr1").shape[0] == 2


def test_another_sequence_gives_its_own_features(gff):
    table = read_annotations(gff, "chr2")
    assert table[["start", "end", "name"]].values.tolist() == [
        [10, 20, "gamma"]
    ]


def test_bed_coordinates_are_taken_as_they_are(bed):
    table = read_annotations(bed, "chr1")
    assert table[["start", "end"]].values.tolist() == [[10, 20], [300, 400]]


def test_bed_names_strands_and_missing_columns(bed):
    table = read_annotations(bed, "chr1")
    assert table.name.tolist() == ["10-20", "regionB"]
    assert table.strand.tolist() == ["", "-"]
    assert table.note.tolist() == ["", ""]


def test_bed_ignores_track_browser_and_comment_lines(bed):
    assert read_annotations(bed, "chr2").name.tolist() == ["other"]


def test_a_sequence_named_like_a_header_word_is_data(tmp_path):
    path = tmp_path / "x.bed"
    path.write_text("track1\t1\t2\ttk\n")
    assert read_annotations(path, "track1").name.tolist() == ["tk"]


@pytest.mark.parametrize("name", ["genes.GFF", "genes.gff", "genes.gff3"])
def test_the_gff_suffixes_are_recognised(tmp_path, name):
    path = tmp_path / name
    path.write_text(GFF)
    assert read_annotations(path, "chr2").shape[0] == 1


def test_a_compressed_file_is_read(tmp_path):
    path = tmp_path / "genes.gff.gz"
    with gzip.open(path, "wt") as handle:
        handle.write(GFF)
    assert read_annotations(path, "chr1").shape[0] == 2
    bed = tmp_path / "regions.bed.gz"
    with gzip.open(bed, "wt") as handle:
        handle.write(BED)
    assert read_annotations(bed, "chr1").shape[0] == 2


def test_an_unknown_suffix_is_refused(tmp_path):
    path = tmp_path / "genes.txt"
    path.write_text(GFF)
    with pytest.raises(ValueError, match=r"Cannot tell the format"):
        read_annotations(path, "chr1")


def test_a_file_without_a_suffix_is_refused(tmp_path):
    path = tmp_path / "genes"
    path.write_text(GFF)
    with pytest.raises(ValueError, match=r"Cannot tell the format"):
        read_annotations(path, "chr1")


def test_an_unknown_sequence_lists_the_ones_in_the_file(gff):
    with pytest.raises(ValueError, match=r"'chrX'.*chr1, chr2"):
        read_annotations(gff, "chrX")


def test_the_list_of_sequences_in_the_error_is_short(tmp_path):
    path = tmp_path / "many.bed"
    path.write_text("".join(f"s{i}\t1\t2\n" for i in range(9)))
    with pytest.raises(ValueError, match=r"s0, s1, s2, s3, s4, \.\.\."):
        read_annotations(path, "nope")


def test_a_sequence_without_the_feature_gives_an_empty_table(gff):
    table = read_annotations(gff, "chr1", feature="tRNA")
    assert table.empty
    assert table.columns.tolist() == COLUMNS
    assert table.start.dtype == np.int64


def test_an_empty_file_is_refused_with_a_clear_message(tmp_path):
    path = tmp_path / "empty.bed"
    path.write_text("# nothing\n")
    with pytest.raises(ValueError, match="no data lines"):
        read_annotations(path, "chr1")


def test_a_short_gff_line_names_the_line(tmp_path):
    path = tmp_path / "bad.gff"
    path.write_text("##gff-version 3\nchr1\tx\tgene\t1\t2\n")
    with pytest.raises(ValueError, match=r"line 2.*9 tab-separated"):
        read_annotations(path, "chr1")


def test_a_short_bed_line_names_the_line(tmp_path):
    path = tmp_path / "bad.bed"
    path.write_text("chr1\t1\n")
    with pytest.raises(ValueError, match=r"line 1.*at least 3"):
        read_annotations(path, "chr1")


def test_coordinates_that_are_not_integers_are_refused(tmp_path):
    path = tmp_path / "bad.bed"
    path.write_text("chr1\ta\t2\n")
    with pytest.raises(ValueError, match=r"must be integers"):
        read_annotations(path, "chr1")


def test_an_end_before_the_start_is_refused(tmp_path):
    path = tmp_path / "bad.bed"
    path.write_text("chr1\t20\t10\n")
    with pytest.raises(ValueError, match=r"end 10 is before the start 20"):
        read_annotations(path, "chr1")


def table(*intervals):
    return pd.DataFrame(intervals, columns=["start", "end"])


def test_overlapping_features_get_different_lanes():
    lanes = assign_lanes(table((0, 10), (5, 15), (8, 20)))
    assert lanes.tolist() == [0, 1, 2]


def test_a_feature_reuses_the_first_free_lane():
    lanes = assign_lanes(table((0, 10), (5, 15), (10, 20), (15, 25)))
    assert lanes.tolist() == [0, 1, 0, 1]


def test_features_that_only_touch_share_a_lane():
    assert assign_lanes(table((0, 10), (10, 20))).tolist() == [0, 0]


def test_lanes_follow_the_row_order_of_the_table():
    lanes = assign_lanes(table((10, 20), (0, 15), (30, 40)))
    assert lanes.tolist() == [1, 0, 0]


def test_no_features_need_no_lanes():
    lanes = assign_lanes(table())
    assert lanes.tolist() == []
    assert lanes.dtype == int


def test_no_two_features_in_a_lane_overlap():
    rng = np.random.default_rng(1)
    start = rng.integers(0, 1000, 200)
    length = rng.integers(1, 80, 200)
    frame = pd.DataFrame({"start": start, "end": start + length})
    frame["lane"] = assign_lanes(frame)
    for _, lane in frame.groupby("lane"):
        ordered = lane.sort_values("start")
        starts = ordered.start.to_numpy()[1:]
        ends = ordered.end.to_numpy()[:-1]
        assert (starts >= ends).all()


def test_lanes_need_start_and_end_columns():
    with pytest.raises(ValueError, match="need the columns"):
        assign_lanes(pd.DataFrame({"start": [1]}))


def test_lanes_refuse_a_feature_that_ends_before_it_starts():
    with pytest.raises(ValueError, match="ends before it starts"):
        assign_lanes(table((10, 5)))


def test_a_bed_file_is_not_cut_at_the_fasta_marker(tmp_path):
    path = tmp_path / "x.bed"
    path.write_text("chr1\t0\t1\n##FASTA\nchr1\t2\t3\n")
    assert read_annotations(path, "chr1").start.tolist() == [0, 2]


@pytest.mark.parametrize("word", ["track", "browser"])
def test_a_bed_record_on_a_sequence_named_like_a_directive_is_data(
    tmp_path, word
):
    path = tmp_path / "x.bed"
    path.write_text(f"{word} name=x\n{word}\t1\t2\ta\n")
    assert read_annotations(path, word).name.tolist() == ["a"]


@pytest.mark.parametrize("word", ["track", "browser"])
def test_a_gff_record_on_a_sequence_named_like_a_directive_is_data(
    tmp_path, word
):
    path = tmp_path / "x.gff"
    path.write_text(f"{word}\tx\tgene\t1\t2\t.\t+\t.\tID=a\n")
    assert read_annotations(path, word).name.tolist() == ["a"]


def test_a_gff_feature_without_name_or_id_is_named_by_its_interval(
    tmp_path,
):
    path = tmp_path / "x.gff"
    path.write_text("chr1\tx\tgene\t101\t200\t.\t+\t.\t.\n")
    assert read_annotations(path, "chr1").name.tolist() == ["100-200"]


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("x.gff", "chr1\tx\tgene\t0\t1\t.\t+\t.\tID=a\n"),
        ("x.bed", "chr1\t-1\t1\n"),
    ],
)
def test_a_start_below_the_first_position_is_refused(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    with pytest.raises(ValueError, match=r"is below"):
        read_annotations(path, "chr1")


def test_the_smallest_intervals_are_accepted(tmp_path):
    gff = tmp_path / "x.gff"
    gff.write_text("chr1\tx\tgene\t1\t1\t.\t+\t.\tID=a\n")
    bed = tmp_path / "x.bed"
    bed.write_text("chr1\t0\t0\n")
    assert read_annotations(gff, "chr1")[["start", "end"]].values.tolist() == [
        [0, 1]
    ]
    assert read_annotations(bed, "chr1")[["start", "end"]].values.tolist() == [
        [0, 0]
    ]


def test_a_comment_that_starts_like_the_fasta_marker_does_not_end_a_gff(
    tmp_path,
):
    path = tmp_path / "x.gff"
    path.write_text(
        "##FASTAfoo\n"
        "chr1\tmaker\tgene\t1\t10\t.\t+\t.\tID=g1\n"
        "##FASTA\n"
        "chr1\tmaker\tgene\t21\t30\t.\t+\t.\tID=g2\n"
    )
    assert read_annotations(path, "chr1").start.tolist() == [0]
