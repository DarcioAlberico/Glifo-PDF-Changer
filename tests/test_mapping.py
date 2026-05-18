import json

from app.replacement.mapping import default_mapping, load_mapping


def test_default_mapping_has_chess_piece_classes():
    mapping = default_mapping()

    assert mapping.replacement_for_class("knight") == "N"
    assert mapping.replacement_for_class("white_knight") == "N"
    assert mapping.replacement_for_class("black_knight") == "N"
    assert mapping.class_for_glyph("\u2658") == "knight"
    assert mapping.class_for_glyph("\u265e") == "knight"


def test_load_mapping_merges_custom_values(tmp_path):
    path = tmp_path / "mapping.json"
    path.write_text(
        json.dumps({"replacements": {"white_knight": "C"}, "source_glyphs": {"X": "white_knight"}}),
        encoding="utf-8",
    )

    mapping = load_mapping(path)

    assert mapping.replacement_for_class("knight") == "C"
    assert mapping.replacement_for_class("white_knight") == "C"
    assert mapping.replacement_for_class("black_queen") == "Q"
    assert mapping.class_for_glyph("X") == "knight"


def test_load_mapping_collapses_legacy_black_and_white_defaults(tmp_path):
    path = tmp_path / "legacy_mapping.json"
    path.write_text(
        json.dumps(
            {
                "replacements": {
                    "white_rook": "R",
                    "black_rook": "r",
                    "white_queen": "Q",
                    "black_queen": "q",
                }
            }
        ),
        encoding="utf-8",
    )

    mapping = load_mapping(path)

    assert mapping.replacement_for_class("rook") == "R"
    assert mapping.replacement_for_class("queen") == "Q"
