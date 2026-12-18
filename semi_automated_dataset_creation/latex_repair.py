r"""LaTeX commands such as \frac, \beta, \theta and \right start with a valid JSON escape.

If a model writes them with a single backslash, json.loads succeeds and silently turns
"\frac" into a form feed + "rac". `escape_latex` prevents that before parsing;
`repair_latex` undoes it in text that was already parsed.
"""
import re

# what follows the eaten letter, for escapes that can also be genuine whitespace
_TAB = r'(?=heta\b|o\b|imes\b|ext\b|extbf\b|an\b|anh\b|frac|au\b|ilde\b|riangle|op\b)'
_CR = r'(?=ight|ho\b|angle\b|m\b|floor\b|ceil\b)'
_NEWLINE = r'(?:(?=abla\b|eq\b|mid\b)|(?<=[$({_^]\n)(?=u\b|ot\b|eg\b))'

_REPAIRS = [(re.compile(pattern), replacement) for pattern, replacement in (
    ('\x0c', r'\\f'),
    ('\x08', r'\\b'),
    ('\t' + _TAB, r'\\t'),
    ('\r' + _CR, r'\\r'),
    ('\n' + _NEWLINE, r'\\n'),
)]


def repair_latex(text: str) -> str:
    for pattern, replacement in _REPAIRS:
        text = pattern.sub(replacement, text)
    return text


def escape_latex(raw_json: str) -> str:
    """Double every backslash in raw JSON that can't be an intended JSON escape."""
    def fix(match):
        char, rest = match.groups()
        if char in '"\\/':
            return match.group(0)
        if char == 'u' and re.match(r'[0-9a-fA-F]{4}', rest):
            return match.group(0)
        if char == 'n' and not re.match(r'(?:abla|eq|mid)\b', rest):
            return match.group(0)
        if char in 'tr' and not rest[:1].isalpha():
            return match.group(0)
        return '\\' + match.group(0)

    return re.sub(r'\\(.)([A-Za-z0-9]*)', fix, raw_json)
