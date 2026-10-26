"""Build ``docs/IMU_Motion_Section.docx`` without third-party dependencies.

The document embeds the four IMU-motion figures and a short explanation in the
style of the mid-term report. It uses only the standard library, so any Python
can run it::

    python scripts\\make_word_doc.py
"""

from __future__ import annotations

import html
import struct
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "docs"
OUTPUT = DOCS / "IMU_Motion_Section.docx"
EMU_PER_INCH = 914400
MAX_WIDTH_IN = 6.0
MAX_HEIGHT_IN = 7.2

FIGURES = [
    (
        "fig1_imu_pipeline.png",
        "Fig. 1. IMU inter-frame motion estimation pipeline. Gyro and "
        "accelerometer samples are aligned to each frame pair with "
        "global_timestamp_ns. Rotation comes from gyroscope integration "
        "(Rodrigues), translation from gravity-compensated double integration, "
        "and the result is optionally transformed into the color frame with "
        "motion_imu_to_color.",
        "The gyroscope angular velocities are integrated over [t0, t1] with "
        "Rodrigues' formula to obtain R10 = Exp([\u0394\u03b8]), where "
        "\u0394\u03b8 = \u03a3 \u03c9_k dt_k. For translation, gravity is "
        "initialized from a static 0.5 s accelerometer window as g0 = "
        "\u2212mean(f_b). Each specific-force sample is rotated into frame 0, "
        "compensated by adding g0, and integrated twice with the trapezoidal "
        "rule to obtain the displacement p_n; the translation follows as "
        "t10 = \u2212R10 p_n.",
    ),
    (
        "fig2_imu_motion_real.png",
        "Fig. 2. Per-pair IMU inter-frame motion on physical recording "
        "20261007_075947 (IMU frame). Top: roll, pitch, and yaw of R10. "
        "Bottom: x, y, z of t10.",
        "On the physical recordings the recovered rotation is on the order of "
        "0.1\u00b0 per frame pair and the translation on the order of 0.2 mm, "
        "consistent with the slow camera motion of this sequence. Pairs without "
        "an IMU sample are skipped.",
    ),
    (
        "fig3_gravity_compensation.png",
        "Fig. 3. Gravity compensation on physical recording 20260926_102608b. "
        "Left: raw accelerometer specific force. Right: double integration of "
        "the z channel with and without gravity removal; the uncompensated "
        "channel drifts quadratically while the compensated channel stays flat.",
        "Because the accelerometer measures specific force, integrating it "
        "without removing gravity turns the 9.8 m/s\u00b2 gravity reaction into "
        "a quadratic position drift. Subtracting the static-window gravity "
        "estimate removes this drift and leaves only the true linear "
        "acceleration.",
    ),
    (
        "fig4_imu_vs_vo.png",
        "Fig. 4. IMU motion versus visual motion on physical recording "
        "20260926_155419. Visual motion is estimated by depth back-projection "
        "and PnP-RANSAC. Median angular residual 0.84\u00b0 and median "
        "translation residual 5.6 mm over 53 frame pairs.",
        "The IMU estimate is converted into the color frame and compared "
        "against the two-frame visual pose. The visual side shown here is a "
        "local PnP-RANSAC placeholder; in the final report it is replaced by "
        "the team's visual-motion output. The close agreement supports using "
        "the IMU motion as the predicted camera motion in the reliability "
        "residual.",
    ),
]


def _esc(text: str) -> str:
    return html.escape(text, quote=False)


def _png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as handle:
        header = handle.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"not a PNG: {path}")
    width, height = struct.unpack(">II", header[16:24])
    return width, height


def _paragraph(text: str, align: str | None = None, bold: bool = False,
               italic: bool = False, size: int = 21, after: int = 120) -> str:
    ppr = f'<w:spacing w:after="{after}"/>'
    if align:
        ppr += f'<w:jc w:val="{align}"/>'
    rpr = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/>'
    if bold:
        rpr += "<w:b/>"
    if italic:
        rpr += "<w:i/>"
    rpr += f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>'
    return (
        f"<w:p><w:pPr>{ppr}</w:pPr>"
        f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{_esc(text)}</w:t></w:r>'
        f"</w:p>"
    )


def _image_paragraph(rid: int, width_emu: int, height_emu: int) -> str:
    return (
        "<w:p><w:pPr><w:jc w:val=\"center\"/><w:spacing w:after=\"120\"/></w:pPr>"
        "<w:r><w:drawing>"
        '<wp:inline distT="0" distB="0" distL="0" distR="0">'
        f'<wp:extent cx="{width_emu}" cy="{height_emu}"/>'
        f'<wp:docPr id="{rid}" name="Picture {rid}"/>'
        "<a:graphic><a:graphicData "
        'uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        "<pic:pic>"
        f'<pic:nvPicPr><pic:cNvPr id="{rid}" name="Picture {rid}"/><pic:cNvPicPr/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="rId{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{width_emu}" cy="{height_emu}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
        "</pic:pic>"
        "</a:graphicData></a:graphic>"
        "</wp:inline>"
        "</w:drawing></w:r></w:p>"
    )


def _content_types() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Default Extension="png" ContentType="image/png"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )


def _root_rels() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        "</Relationships>"
    )


def _document_rels(count: int) -> str:
    parts = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
    ]
    for rid in range(1, count + 1):
        parts.append(
            f'<Relationship Id="rId{rid}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
            f'Target="media/image{rid}.png"/>'
        )
    parts.append("</Relationships>")
    return "".join(parts)


def _build_document() -> tuple[str, list[tuple[int, int]]]:
    paragraphs: list[str] = []
    sizes: list[tuple[int, int]] = []

    paragraphs.append(
        _paragraph("IMU Inter-Frame Motion Estimation", align="center",
                   bold=True, size=32, after=120)
    )
    paragraphs.append(
        _paragraph(
            "GrassVIO: A Vegetation-Aware Visual Front End for Robust "
            "Visual-Inertial Odometry",
            align="center", italic=True, size=20, after=240,
        )
    )
    paragraphs.append(
        _paragraph(
            "This section describes how the relative camera motion "
            "(R10, t10) over a frame interval [t0, t1] is estimated from the "
            "gyroscope and accelerometer. The convention matches the visual "
            "front end: P1 = R10 P0 + t10, with t10 expressed in the ending "
            "frame. The IMU estimate supplies the predicted camera motion "
            "used to form the residual in Eq. (2) of the main report.",
            align="both", after=180,
        )
    )

    for filename, caption, explanation in FIGURES:
        image_path = DOCS / filename
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        px_width, px_height = _png_size(image_path)
        scale = min(MAX_WIDTH_IN / px_width, MAX_HEIGHT_IN / px_height)
        width_in = px_width * scale
        height_in = px_height * scale
        width_emu = int(round(width_in * EMU_PER_INCH))
        height_emu = int(round(height_in * EMU_PER_INCH))
        sizes.append((width_emu, height_emu))

        paragraphs.append(_image_paragraph(len(sizes), width_emu, height_emu))
        paragraphs.append(_paragraph(caption, align="center", bold=True,
                                     size=18, after=80))
        paragraphs.append(_paragraph(explanation, align="both", after=180))

    paragraphs.append(
        _paragraph(
            "Reproduction: run \u201cpython -m imu <dataset> --method basic "
            "--out imu_motion.csv\u201d with PYTHONPATH=src, then "
            "\u201cpython scripts\\make_report_figs.py\u201d to regenerate "
            "Fig. 4.",
            align="both", italic=True, size=19, after=0,
        )
    )

    body = "".join(paragraphs)
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document '
        'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        "<w:body>"
        f"{body}"
        '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" '
        'w:header="720" w:footer="720" w:gutter="0"/></w:sectPr>'
        "</w:body></w:document>"
    )
    return document, sizes


def main() -> int:
    document, sizes = _build_document()
    with zipfile.ZipFile(OUTPUT, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", _content_types())
        archive.writestr("_rels/.rels", _root_rels())
        archive.writestr("word/document.xml", document)
        archive.writestr("word/_rels/document.xml.rels", _document_rels(len(FIGURES)))
        for index, (filename, _, _) in enumerate(FIGURES, start=1):
            archive.write(DOCS / filename, f"word/media/image{index}.png")
    print(f"wrote {OUTPUT} ({len(FIGURES)} figures, {len(sizes)} images)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
