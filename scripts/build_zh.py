"""Run python scripts/build_zh.py after editing the English homepage or its translations.

The English HTML supplies the layout, results and media for both static pages.
Translate prose in homepage.zh-CN.json. Each {} keeps the next number in the
source, including its original precision. Use --check to test without writing.
"""

import argparse
import hashlib
import json
import re
from html import escape, unescape
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "index.html"
TARGET = ROOT / "zh" / "index.html"
MESSAGES = Path(__file__).with_name("homepage.zh-CN.json")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
ASSET = re.compile(r'assets/(?:frontier\.(?:css|js)|discovery-frontier\.(?:en|zh-CN)\.vtt)(?:\?v=\w+)?')


def version(match):
    path = match[0].partition("?")[0]
    digest = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
    return f"{path}?v={digest[:10]}"


def timings(language):
    track = ROOT / "assets" / f"discovery-frontier.{language}.vtt"
    return [line for line in track.read_text(encoding="utf-8").splitlines() if " --> " in line]


class ChinesePage(HTMLParser):
    """Preserve source markup and group inline emphasis with its sentence."""

    def __init__(self):
        super().__init__()
        self.messages = json.loads(MESSAGES.read_text(encoding="utf-8"))
        self.unused = set(self.messages)
        self.output = []
        self.sentence = []

    def translate(self, text):
        key = NUMBER.sub("{}", text.strip())
        if key not in self.messages:
            return text
        self.unused.discard(key)
        translation = self.messages[key]
        numbers = NUMBER.findall(text)
        if translation.count("{}") != len(numbers):
            raise ValueError(f"Check the numeric placeholders for {key!r}")
        return translation.format(*numbers)

    def flush(self):
        self.output.append(self.translate("".join(self.sentence)).replace("\xa0", "&nbsp;"))
        self.sentence.clear()

    def handle_decl(self, decl):
        self.output.append(f"<!{decl}>")

    def handle_comment(self, data):
        self.flush()
        self.output.append(f"<!--{data}-->")

    def handle_data(self, data):
        self.sentence.append(escape(data, quote=False))

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        if tag in ("em", "strong"):
            self.sentence.append(f"</{tag}>")
        else:
            self.flush()
            self.output.append(f"</{tag}>")

    def handle_starttag(self, tag, attrs):
        raw = self.get_starttag_text()
        if tag in ("em", "strong", "br"):
            self.sentence.append(raw)
            return
        self.flush()
        fields = dict(attrs)
        if tag == "html":
            raw = '<html lang="zh-Hans">'
        elif fields.get("class") == "nav-lang":
            raw = raw.replace('href="zh/"', 'href="../"').replace('"zh-Hans"', '"en"')
        elif fields.get("class") == "hero-reproduce":
            raw = raw.replace("#run-a-smoke-test", "/blob/main/README.zh-CN.md#运行单步测试")
        elif fields.get("rel") == "canonical" or fields.get("property") == "og:url":
            raw = raw.replace('/discovery-frontier/"', '/discovery-frontier/zh/"')
        elif fields.get("property") == "og:locale":
            raw = raw.replace("en_US", "zh_CN")
        elif fields.get("property") == "og:locale:alternate":
            raw = raw.replace("zh_CN", "en_US")
        elif tag == "track" and fields.get("srclang") == "zh-Hans":
            raw = raw[:-1] + " default>"
        raw = re.sub(r'((?:href|src|srcset|poster)=")(?=assets/|results/)', r"\1../", raw)
        raw = re.sub(r'((?:aria-label|alt|title|content|data-pause)=")([^"]*)"', self.attribute, raw)
        self.output.append(raw)

    def attribute(self, match):
        return match[1] + escape(self.translate(unescape(match[2]))) + '"'

    def render(self, source):
        self.feed(source)
        self.close()
        self.flush()
        if self.unused:
            raise ValueError(f"Update {MESSAGES.name} for changed source text: {sorted(self.unused)}")
        return "".join(self.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Report outdated pages without writing them")
    args = parser.parse_args()
    if timings("zh-CN") != timings("en"):
        parser.error("Align the Chinese subtitle timings with the English film captions.")
    english = ASSET.sub(version, SOURCE.read_text(encoding="utf-8"))
    chinese = ChinesePage().render(english)
    for path, expected in ((SOURCE, english), (TARGET, chinese)):
        if path.exists() and path.read_text(encoding="utf-8") == expected:
            continue
        if args.check:
            parser.error(f"Run python scripts/build_zh.py to update {path.relative_to(ROOT)}")
        path.parent.mkdir(exist_ok=True)
        path.write_text(expected, encoding="utf-8")


if __name__ == "__main__":
    main()
