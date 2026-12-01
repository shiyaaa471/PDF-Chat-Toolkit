"""
pptx_style_helpers.py
-----------------------
Shared slide-building code used by both ai_narrative.py (Claude) and
gemini_narrative.py (Gemini), so the "DeckSpark look" (themed gradient
background + motif) and Tamil font handling only has to be written once.

Two things are new here compared to the original plain-white decks:
  1. Themed backgrounds (see theme_visuals.py) instead of a flat white
     slide with a thin colored bar.
  2. Language-aware fonts: when language="ta", every run is explicitly
     set to a Tamil-capable typeface (Nirmala UI, matching what DeckSpark
     uses for its Tamil .pptx export) on both the "latin" and "complex
     script" typeface slots, since Tamil is a complex script and some
     renderers only look at one slot or the other.
"""

from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn

import theme_visuals

_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
_WHITE_DIM = RGBColor(0xE8, 0xE9, 0xED)

FONT_EN = "Segoe UI"
FONT_TA = "Nirmala UI"  # Windows-standard Tamil-capable font, also what DeckSpark's .pptx export uses


def font_for(language):
    return FONT_TA if language == "ta" else FONT_EN


def set_run_font(run, language, size_pt, bold=False, color=_WHITE):
    """Sets size/bold/color and, importantly, the actual typeface on both
    the latin and complex-script slots -- setting only run.font.name
    covers latin text but Tamil glyphs are complex-script and some
    PowerPoint/LibreOffice renderers fall back to a default (sometimes
    glyph-less) font unless a:cs is set too."""
    face = font_for(language)
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = face

    rPr = run._r.get_or_add_rPr()
    for tag in ("a:latin", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None:
            el = rPr.makeelement(qn(tag), {})
            rPr.append(el)
        el.set("typeface", face)


def add_full_bleed_background(slide, prs, theme_key, big):
    """Adds the themed gradient+motif PNG as a full-bleed background image,
    behind everything else on the slide."""
    path = theme_visuals.get_background_path(theme_key, big)
    slide.shapes.add_picture(path, 0, 0, width=prs.slide_width, height=prs.slide_height)


def add_translucent_panel(slide, left, top, width, height, alpha_pct=42):
    """A soft dark rounded panel behind text, so text stays legible over a
    busy gradient. alpha_pct is opacity (0 = invisible, 100 = solid)."""
    from pptx.enum.shapes import MSO_SHAPE

    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor(0x0A, 0x0B, 0x0E)
    shape.line.fill.background()
    shape.shadow.inherit = False

    spPr = shape.fill._xPr
    solidFill = spPr.find(qn("a:solidFill"))
    srgbClr = solidFill.find(qn("a:srgbClr")) if solidFill is not None else None
    if srgbClr is not None:
        alpha = srgbClr.makeelement(qn("a:alpha"), {"val": str(int(alpha_pct * 1000))})
        srgbClr.append(alpha)
    return shape


def build_ai_deck(items, output_path, deck_title, subtitle_text, language="en", theme="aurora"):
    """Builds the full slide deck for an AI-summarized book/document.

    items: list of {"title": str, "bullets": [str, ...]}
    Produces: 1 title slide + 1 slide per item, each with the themed
    background, a translucent panel, and language-correct fonts.
    """
    from pptx import Presentation

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # --- title slide ---
    slide = prs.slides.add_slide(blank)
    add_full_bleed_background(slide, prs, theme, big=True)
    panel = add_translucent_panel(slide, Inches(0.7), Inches(2.6), Inches(11.9), Inches(2.2), alpha_pct=38)

    tb = slide.shapes.add_textbox(Inches(1.0), Inches(2.85), Inches(11.3), Inches(1.2))
    p = tb.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = deck_title
    set_run_font(r, language, 34, bold=True, color=_WHITE)

    sub = slide.shapes.add_textbox(Inches(1.0), Inches(4.0), Inches(11.3), Inches(0.6))
    sp = sub.text_frame.paragraphs[0]
    sr = sp.add_run()
    sr.text = subtitle_text
    set_run_font(sr, language, 15, bold=False, color=_WHITE_DIM)

    # --- content slides ---
    for i, item in enumerate(items):
        slide = prs.slides.add_slide(blank)
        add_full_bleed_background(slide, prs, theme, big=False)
        add_translucent_panel(slide, Inches(0.55), Inches(0.5), Inches(12.2), Inches(6.5), alpha_pct=34)

        title_box = slide.shapes.add_textbox(Inches(0.9), Inches(0.75), Inches(11.5), Inches(1.0))
        p = title_box.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = item["title"]
        set_run_font(r, language, 27, bold=True, color=_WHITE)

        body_box = slide.shapes.add_textbox(Inches(1.1), Inches(1.9), Inches(11.0), Inches(4.8))
        tf = body_box.text_frame
        tf.word_wrap = True
        for j, bullet in enumerate(item["bullets"]):
            p = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
            r = p.add_run()
            r.text = f"—  {bullet}"
            set_run_font(r, language, 18, bold=False, color=_WHITE_DIM)
            p.space_after = Pt(16)

    prs.save(output_path)
