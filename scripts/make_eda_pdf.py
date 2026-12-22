"""Convert EDA_V2.md to standalone HTML and PDF (pandoc -> tectonic, DejaVu fonts)."""
import os
import pypandoc

os.chdir("reports/eda_v2")

common = [
    "-V", "geometry:margin=2.2cm",
    "-V", "colorlinks=true",
    "-V", "mainfont=DejaVu Serif",
    "-V", "monofont=DejaVu Sans Mono",
    "--resource-path=.",
]

# HTML (self-contained, images embedded)
pypandoc.convert_file("EDA_V2.md", "html", outputfile="EDA_V2.html", format="markdown",
                      extra_args=["--standalone", "--embed-resources",
                                  "--metadata", "title=Novartis Breast Cancer — EDA v2",
                                  "-V", "fontsize=10pt"])

# PDF
pypandoc.convert_file("EDA_V2.md", "pdf", outputfile="EDA_V2.pdf", format="markdown",
                      extra_args=["--pdf-engine=/opt/data/tectonic", "--toc", "--toc-depth=2"] + common)

print("HTML and PDF written")
