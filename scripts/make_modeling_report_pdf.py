"""Render the modeling-report notebook to PDF via pandoc -> tectonic (colored code)."""
import pypandoc

extra = [
    "--pdf-engine=/opt/data/tectonic",
    "--highlight-style=pygments",
    "-H", "reports/models/_pdf_highlighting_header.tex",
    "--toc", "--toc-depth=2",
    "--resource-path=reports/modeling_report",
    "-V", "geometry:margin=2.2cm",
    "-V", "colorlinks=true",
    "-V", "linkcolor=NavyBlue",
    "-V", "urlcolor=blue",
    "-V", "mainfont=DejaVu Serif",
    "-V", "monofont=DejaVu Sans Mono",
    "-V", "fontsize=10pt",
]
pypandoc.convert_file(
    "notebooks/novartis_modeling_report.ipynb",
    "pdf",
    outputfile="reports/modeling_report/novartis_modeling_report.pdf",
    format="ipynb",
    extra_args=extra,
)
print("PDF written")
