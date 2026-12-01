"""
markdown_lite.py
------------------
Gemini's answers naturally come back with light markdown -- **bold**
spans, "* " bullet lines -- since that's how it's trained to structure
explanations. Neither the CLI (plain terminal text) nor the GUI (a plain
CTkLabel) rendered that specially before, so people saw literal asterisk
characters cluttering the answer instead of actual formatting.

This module only PARSES that structure into a neutral form; each
interface renders it its own way -- chatpdf.py turns it into ANSI bold
for the terminal, chatpdf_gui.py turns it into real bold text + bullet
indentation in a Tk Text widget. Deliberately minimal: just **bold** and
"* "/"- " bullets, since that covers what Gemini actually produces here --
not a full markdown/CommonMark implementation.
"""

import re

_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")


def parse_line(line):
    """Returns (is_bullet, segments) for one line, where segments is a
    list of (text, is_bold) tuples in order."""
    stripped = line.strip()
    is_bullet = stripped.startswith("* ") or stripped.startswith("- ")
    content = stripped[2:] if is_bullet else line

    segments = []
    pos = 0
    for m in _BOLD_RE.finditer(content):
        if m.start() > pos:
            segments.append((content[pos:m.start()], False))
        segments.append((m.group(1), True))
        pos = m.end()
    if pos < len(content):
        segments.append((content[pos:], False))
    if not segments:
        segments = [("", False)]
    return is_bullet, segments


def parse_text(text):
    """Returns a list of (is_bullet, segments) -- one entry per line."""
    return [parse_line(line) for line in text.split("\n")]
