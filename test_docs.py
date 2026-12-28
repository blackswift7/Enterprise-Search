"""Keep the English and Persian documentation in step."""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).parent
PAIRS = [("README.md", "README.fa.md")]
PAIRS += [(f"docs/{name}.md", f"docs/{name}.fa.md") for name in ("report", "retrieval", "answers")]
CODE = re.compile(r"^```.*?^```$", re.S | re.M)
LINK = re.compile(r"\]\((?!https?:|#)([^)#]+)\)")


def structure(text: str) -> tuple:
    """Return the parts that must match: code blocks, heading levels, and table row count."""
    prose = CODE.sub("", text)
    return CODE.findall(text), re.findall(r"^#+(?= )", prose, re.M), len(re.findall(r"^\|", prose, re.M))


class DocumentationTest(unittest.TestCase):
    def test_both_languages_have_the_same_structure(self):
        for english, persian in PAIRS:
            with self.subTest(page=english):
                pages = [(ROOT / page).read_text(encoding="utf-8") for page in (english, persian)]
                self.assertEqual(structure(pages[0]), structure(pages[1]))

    def test_local_links_exist(self):
        for page in (ROOT / name for pair in PAIRS for name in pair):
            for target in LINK.findall(page.read_text(encoding="utf-8")):
                with self.subTest(page=page.name, target=target):
                    self.assertTrue((page.parent / target).exists())


if __name__ == "__main__":
    unittest.main()
