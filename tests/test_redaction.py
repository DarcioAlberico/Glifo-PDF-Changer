import fitz

from app.models import ReplacementOperation
from app.replacement.redaction import apply_replacements


def test_apply_replacements_exports_pdf(tmp_path):
    input_pdf = tmp_path / "input.pdf"
    output_pdf = tmp_path / "output.pdf"

    document = fitz.open()
    page = document.new_page(width=200, height=200)
    page.insert_text(fitz.Point(50, 100), "X", fontsize=18)
    document.save(str(input_pdf))
    document.close()

    operation = ReplacementOperation(
        page_index=0,
        bbox_pdf=(45, 75, 90, 115),
        replacement_text="N",
        mode="redaction",
    )

    result = apply_replacements(input_pdf, output_pdf, [operation])

    assert result == output_pdf
    assert output_pdf.exists()
    with fitz.open(output_pdf) as exported:
        assert exported.page_count == 1
        assert "N" in exported.load_page(0).get_text("text")
