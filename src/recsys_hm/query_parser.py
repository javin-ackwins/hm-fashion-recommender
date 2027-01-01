"""Turn a typed sentence into search filters. Two helpers share the work:

    rules      colours, departments and "not ..." parts: exact, instant, always the same
    small LLM  what does the customer MEAN? ("something to hold up my trousers" -> belt)

The LLM (running locally in Ollama) never picks products. It only names items in everyday
words, and our code translates those into product types that exist in the catalogue.
"""

import json
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass, field

import polars as pl

from recsys_hm.search import ProductSearch, reciprocal_rank_fusion
from recsys_hm.search_eval import COLOUR, DEPARTMENTS, GROUP, PATTERN, TYPE

OLLAMA_URL = "http://localhost:11434/api/chat"
LLM = "qwen2.5:3b"

PROMPT = """You help a clothing shop understand what a customer is searching for. Fill in the JSON form.

- items: the clothing items or accessories that fit the wish, as 1 to 3 common shop names, best one first. If the customer describes a need, name the items that solve it.
- search_text: what the customer wants, in a few simple words.
- patterns: only if the customer asks for one, otherwise [].

Examples:
navy trousers for my husband
{"items": ["trousers"], "search_text": "navy trousers", "patterns": []}
something to hold up my trousers
{"items": ["belt"], "search_text": "belt", "patterns": []}
spotted gloves for skiing
{"items": ["gloves"], "search_text": "warm ski gloves", "patterns": ["Dot"]}
"""

NOT_WORDS = {"not", "no", "without", "except", "nothing", "never", "isn't", "don't"}
NOT_ENDS = {",", ".", ";", "but", "for", "with", "in"}          # a "not ..." part stops here
FILLER = set("a an the any is are it that too very really much so or and nor want like have has "
             "one ones thing things stuff kind color colour colors colours".split())
WHO = {
    "women": "women woman womens ladies lady female wife girlfriend mum mom mother grandma",
    "men": "men man mens male husband boyfriend dad father grandpa",
    "kids": "kids kid children child girl girls boy boys baby babies toddler toddlers newborn "
            "infant son daughter",
}
DEPARTMENT_OF = {word: department for department, words in WHO.items() for word in words.split()}
COLOUR_WORDS = {w: w for w in "black white blue red green yellow pink grey beige brown orange "
                              "turquoise gold silver purple".split()}
COLOUR_WORDS |= {"gray": "grey", "navy": "blue", "burgundy": "red", "cream": "white", "ivory": "white",
                 "khaki": "khaki", "violet": "purple", "lilac": "purple", "golden": "gold"}


@dataclass
class QueryFilters:
    search_text: str
    items: list[str] = field(default_factory=list)
    types: list[str] = field(default_factory=list)
    colours: list[str] = field(default_factory=list)
    patterns: list[str] = field(default_factory=list)
    not_colours: list[str] = field(default_factory=list)
    not_patterns: list[str] = field(default_factory=list)
    not_words: list[str] = field(default_factory=list)
    department: str = "any"
    not_department: str = "none"


def split_wanted(query: str) -> tuple[list[str], list[str]]:
    """Separate what the customer wants from what they don't.

    "trousers but not jeans for men" -> (trousers, for, men) and (jeans)
    """
    text = query.lower().replace("\u2019", "'").replace("'s", "")
    wanted, unwanted, in_not_part, just_started = [], [], False, False
    for token in re.findall(r"[a-z]+(?:['-][a-z]+)*|[,.;]", text):
        if token in NOT_WORDS:
            in_not_part, just_started = True, True
        elif in_not_part and token in NOT_ENDS and not just_started:
            in_not_part = False
            wanted += [token] if token.isalpha() and token != "but" else []
        elif in_not_part:
            just_started = False
            unwanted += [token] if token not in FILLER | NOT_ENDS else []
        elif token.isalpha() or "-" in token:
            wanted += [token] if token != "but" else []
    while wanted and wanted[-1] in FILLER | NOT_ENDS:           # "dress that is" -> "dress"
        wanted.pop()
    return wanted, unwanted


class QueryParser:
    """Rules + LLM. Answers are remembered, so a repeated query is free."""

    def __init__(self, engine: ProductSearch, model: str = LLM, url: str = OLLAMA_URL,
                 timeout: float = 120, keep_alive: str | int = "30m"):
        # timeout: give up after this many seconds. keep_alive: how long the LLM stays loaded (-1 = always)
        self.timeout, self.keep_alive = timeout, keep_alive
        def values(column: str) -> list[str]:
            found = engine.articles[column].drop_nulls().unique().to_list()
            return sorted(v for v in found if v.lower() not in ("unknown", "undefined", "other"))

        self.engine, self.model, self.url, self.memory = engine, model, url, {}
        self.types, self.patterns = values(TYPE), values(PATTERN)
        self.type_of = dict(engine.articles.select("article_id", TYPE).iter_rows())
        # "Jumpsuit/Playsuit" can be found as "jumpsuit" and as "playsuit"
        self.type_names: dict[str, list[str]] = {}
        for t in self.types:
            for name in {t, *t.split("/")}:
                self.type_names.setdefault(self._root(name), []).append(t)
        self.form = {
            "type": "object",
            "properties": {
                "items": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3},
                "search_text": {"type": "string"},
                "patterns": {"type": "array", "maxItems": 2,
                             "items": {"type": "string", "enum": self.patterns}},
            },
            "required": ["items", "search_text", "patterns"],
        }
        self.prompt = PROMPT + "\nPatterns: " + "; ".join(self.patterns)

    def _root(self, text: str) -> str:
        """"Dresses" and "dress" get the same root."""
        return " ".join(self.engine.stemmer.stemWords(text.lower().split()))

    def _ask(self, query: str) -> dict:
        body = {
            "model": self.model, "stream": False, "format": self.form, "keep_alive": self.keep_alive,
            "options": {"temperature": 0, "seed": 0, "num_ctx": 2048, "num_predict": 150},
            "messages": [{"role": "system", "content": self.prompt},
                         {"role": "user", "content": query}],
        }
        request = urllib.request.Request(self.url, json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(json.load(response)["message"]["content"])

    def find_types(self, item: str) -> list[str]:
        """Everyday word -> catalogue types. A type with that name wins. Otherwise we look at
        the 50 products closest in meaning and take the types that are common among them."""
        if self._root(item) in self.type_names:
            return self.type_names[self._root(item)]
        votes = Counter(self.type_of[a] for a in self.engine.semantic(item, 50))
        return [t for t, n in votes.most_common(4) if n >= 8 and t in self.types]

    def parse(self, query: str) -> QueryFilters:
        if query not in self.memory:
            self.memory[query] = self._parse(query)
        return self.memory[query]

    def _parse(self, query: str) -> QueryFilters:
        wanted, unwanted = split_wanted(query)
        wanted_text = " ".join(wanted) or query
        answer = self._ask(wanted_text)                 # the LLM never sees the "not ..." part
        f = QueryFilters(search_text=(answer.get("search_text") or "").strip() or wanted_text)
        f.items = [i.lower() for i in answer.get("items") or [] if i.strip()]
        f.types = list(dict.fromkeys(t for item in f.items for t in self.find_types(item)))
        f.patterns = [p for p in answer.get("patterns") or [] if p in self.patterns]
        f.colours = list(dict.fromkeys(COLOUR_WORDS[w] for w in wanted if w in COLOUR_WORDS))
        f.department = next((DEPARTMENT_OF[w] for w in wanted if w in DEPARTMENT_OF), "any")

        plain = [p for p in ("Solid", "Melange") if p in self.patterns]
        if "plain" in wanted:
            f.patterns = plain
        for word in unwanted:
            root = self._root(word)
            patterns = [p for p in self.patterns if self._root(p) == root]
            if word in DEPARTMENT_OF:
                f.not_department = DEPARTMENT_OF[word]
            elif word in COLOUR_WORDS:
                f.not_colours.append(COLOUR_WORDS[word])
            elif root in ("pattern", "print"):          # "without a pattern" means plain
                f.patterns = plain
            elif patterns:
                f.not_patterns += patterns
            elif len(word) > 2:
                # "sleeves" -> "sleev" also finds "sleeved". But the root of "skinny" is
                # "skinni", which appears in no product text, so then we keep the word.
                f.not_words.append(root if word.startswith(root) else word.rstrip("s"))
        f.patterns = [p for p in f.patterns if p not in f.not_patterns]
        return f


def _colour_is(colours: list[str]) -> pl.Expr:
    """"gold" also finds the detailed colour "Gold", "grey" does not find "Greyish Beige"."""
    names = pl.concat_str([pl.col(COLOUR).fill_null(""), pl.lit(" "),
                           pl.col("colour_group_name").fill_null("")]).str.to_lowercase()
    return names.str.contains(r"\b(?:" + "|".join(colours) + r")\b")


def matching_articles(articles: pl.DataFrame, f: QueryFilters) -> set[int]:
    """The articles that pass all filters."""
    keep = [pl.lit(True)]
    if f.types:
        keep.append(pl.col(TYPE).is_in(f.types))
    if f.patterns:
        keep.append(pl.col(PATTERN).is_in(f.patterns))
    if f.not_patterns:
        keep.append(~pl.col(PATTERN).is_in(f.not_patterns))
    if f.colours:
        keep.append(_colour_is(f.colours))
    if f.not_colours:
        keep.append(~_colour_is(f.not_colours))
    if f.department != "any":
        keep.append(pl.col(GROUP).is_in(DEPARTMENTS[f.department]))
    if f.not_department != "none":
        keep.append(~pl.col(GROUP).is_in(DEPARTMENTS[f.not_department]))
    text = pl.concat_str([pl.col(c).fill_null("") for c in ("prod_name", TYPE, "detail_desc")],
                         separator=" . ").str.to_lowercase()
    # "Sleeveless", "non-wired" and "without a hood" say the detail is NOT there,
    # so they must not count as having it
    text = text.str.replace_all(r"\b(?:without|no|non)[ -](?:an? )?\w+|\b\w+less\b|\b\w+-free\b", " ")
    for word in f.not_words:
        keep.append(~text.str.contains(word, literal=True))
    return set(articles.filter(pl.all_horizontal(keep))["article_id"].to_list())


def smart_search(engine: ProductSearch, parser: QueryParser, query: str, n: int = 200) -> list[int]:
    """Filters first, then hybrid search inside the products that passed.

    If very few products pass, the normal hybrid results are added at the end,
    so a wrong filter never leaves the customer with an empty page.
    """
    f = parser.parse(query)
    passed = matching_articles(engine.articles, f)
    everything = len(engine.ids)
    wish = " ".join([f.search_text, *(i for i in f.items if i not in f.search_text.lower())])
    # Products with the unwanted detail are already gone. A product that still mentions it
    # says "without underwire" or "sleeveless", and that is exactly what we want on top.
    less = [w + ending for w in f.not_words for ending in ("less", "eless")]   # sleeveless, collarless
    keyword = [a for a in engine.keyword(" ".join([wish, *f.not_words, *less]), everything) if a in passed]
    semantic = [a for a in engine.semantic(wish, everything) if a in passed]
    results = reciprocal_rank_fusion([keyword[:n], semantic[:n]])[:n]
    if len(engine.one_per_product(results)) < 10:
        results += [a for a in engine.hybrid(query, n) if a not in set(results)]
    return results

# "format": self.form is called structured output. It forces the LLM to answer in our form, using only allowed values. This is how companies put LLMs into real systems safely.