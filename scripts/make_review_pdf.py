"""Convert the v6 review notebook to PDF via pandoc -> tectonic."""
import pypandoc

extra = [
    "--pdf-engine=/opt/data/tectonic",
    "--highlight-style=tango",
    "--listings",
    "--toc", "--toc-depth=2",
    "-H", "reports/models/_pdf_listings_header.tex",
    "-V", "geometry:margin=2.2cm",
    "-V", "colorlinks=true",
    "-V", "linkcolor=NavyBlue",
    "-V", "urlcolor=blue",
    "-V", "mainfont=DejaVu Serif",
    "-V", "monofont=DejaVu Sans Mono",
    "-V", "fontsize=10pt",
]
pypandoc.convert_file(
    "notebooks/novartis_breastcancer_v6_review.ipynb",
    "pdf",
    outputfile="reports/models/novartis_breastcancer_v6_review.pdf",
    format="ipynb",
    extra_args=extra,
)
print("PDF written")
