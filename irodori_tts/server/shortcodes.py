"""``{shortcode}`` annotations from the v4 API, rewritten for the v5 model.

v4 checkpoints were steered by emoji, and this server let clients write them
as ``{chuckle}``. v5 drops emoji in favour of English tags written in the text:
``[...]`` delivery and event tags and ``<whisper>…</whisper>``-style scoped
tags (see docs/tag_examples.md). Those pass through here byte for byte.

A known shortcode becomes the v5 tag that describes the same sound or
delivery (every tag below appears in docs/tags.csv). A known shortcode with no
v5 counterpart is removed, so the model never reads its name aloud. Anything
else in braces is left as written.
"""

from __future__ import annotations

import re

SHORTCODE_TAGS: dict[str, str | None] = {
    "angry": "[angry]",
    "anxious": "[anxious]",
    "backchannel": "[affirmative hum]",
    "cheerful": "[cheerful]",
    "chuckle": "[chuckle]",
    "cough": "[cough]",
    "cry": "[crying]",
    "drunk": "[slurred]",
    "echo": None,
    "exasperated": "[exasperated]",
    "fast": "[fast]",
    "gasp": "[gasp]",
    "gentle": "[gentle]",
    "gulp": "[audible gulp]",
    "heavy_breath": "[heavy breath]",
    "humming": "[humming]",
    "joyful": "[joyful]",
    "kiss": "[kiss sound]",
    "lick": None,
    "muffled": "[muffled]",
    "painful": "[pained]",
    "panic": "[panicked]",
    "pant": "[pant]",
    "pause": "[pause]",
    "phone": None,
    "pleading": "[pleading]",
    "relieved": "[relieved]",
    "scream": "[screaming]",
    "shy": "[shy]",
    "sigh": "[sigh]",
    "sleepy": "[sleepy]",
    "slow": "[slow]",
    "surprised": "[surprised]",
    "teasing": "[teasing]",
    "trembling": "[trembling]",
    "tsk": "[tongue click]",
    "whisper": "[whispering]",
    "wondering": "[wondering]",
    "yawn": "[yawn]",
}

_SHORTCODE_RE = re.compile(r"\{([a-z_]+)\}")


def _replace(match: re.Match[str]) -> str:
    name = match.group(1)
    if name not in SHORTCODE_TAGS:
        return match.group(0)
    return SHORTCODE_TAGS[name] or ""


def expand_shortcodes(text: str) -> str:
    """Rewrite known ``{shortcode}``s as v5 tags; leave everything else untouched."""
    return _SHORTCODE_RE.sub(_replace, text)
