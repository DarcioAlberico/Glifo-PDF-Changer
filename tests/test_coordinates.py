from app.pdf.coordinates import PageGeometry, image_rect_to_pdf, pdf_rect_to_image


def test_image_rect_to_pdf_scales_coordinates():
    geometry = PageGeometry(page_width=200, page_height=100, image_width=400, image_height=200)

    assert image_rect_to_pdf((100, 50, 200, 100), geometry) == (50.0, 25.0, 100.0, 50.0)


def test_pdf_rect_to_image_scales_coordinates():
    geometry = PageGeometry(page_width=200, page_height=100, image_width=400, image_height=200)

    assert pdf_rect_to_image((50, 25, 100, 50), geometry) == (100.0, 50.0, 200.0, 100.0)


def test_image_rect_to_pdf_normalizes_and_clamps():
    geometry = PageGeometry(page_width=200, page_height=100, image_width=400, image_height=200)

    assert image_rect_to_pdf((450, 220, -10, -5), geometry) == (0.0, 0.0, 200.0, 100.0)
