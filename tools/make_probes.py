"""Generate the Telugu-source probe sets for experiments E6 (morphology) and E2 (glossary).

    python tools/make_probes.py        # writes probes/morph_te.jsonl and probes/glossary_te.jsonl

Edit the tables here, never the JSONL (a test checks the committed files equal this output).

Every item is ``"review": "pending"``: the Telugu was written without native-speaker review, and
the dialect forms (D2 Rayalaseema -ినాడు past, D3 Telangana -ిండు past, D4 Uttarandhra ఏటి /
సేత్తన్న-) are textbook features that must be checked with speakers from each region before any
probe result is reported. Feature checks are regular expressions on the English output
(case-insensitive); they test whether the morpheme's meaning survived, not translation quality.

Design: most items are minimal pairs (``pair``) that differ in one morpheme - the same noun in
locative/dative/ablative case, the same verb and person in four tense/aspect/polarity forms, a
pronoun with and without the inclusive clitic -ఊ. Verb items are pro-drop (no subject pronoun),
so the person must come from the verb ending.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "probes"

# --- English feature patterns --------------------------------------------------------------
IN = r"\b(in|at|inside|within)\b"
TO = r"\b(to|towards|into)\b"
FROM = r"\bfrom\b"
WITH = r"\b(with|using|by)\b"
ON = r"\b(on|upon|onto)\b"
NEG = r"\bnot\b|n't\b|\bnever\b|\bno\b|\bnobody\b|\bnothing\b|\bnone\b"
FUT = r"\b(will|shall|going to|gonna)\b|'ll\b"
PROG = r"\b(am|is|are)\b[^.?!]{0,25}?\b\w+ing\b|'(m|s|re)\s+(\w+\s+)?\w+ing\b"
PAST_NEG = r"\b(did|has|have|had|was|were)\s*n[o']t\b|\bnever\b|\bnot yet\b"
PERSON = {
    "1sg": r"\bI\b",
    "2sg": r"\byou\b",
    "3sg.m": r"\bhe\b",
    "3sg.nm": r"\b(she|it)\b",
    "1pl": r"\bwe\b",
    "3pl": r"\b(they|he|she)\b",  # -ారు is also the honorific singular
}
PRONOUN = {"1sg": "నేను", "2sg": "నువ్వు", "3sg.m": "అతను", "3sg.nm": "ఆమె", "1pl": "మేము", "3pl": "వాళ్ళు"}
PERSONS = tuple(PERSON)


def chk(feature: str, expect: str | None = None, forbid: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"feature": feature}
    if expect is not None:
        out["expect"] = expect
    if forbid is not None:
        out["forbid"] = forbid
    return out


def item(
    id_: str,
    category: str,
    src: str,
    checks: list[dict[str, Any]],
    *,
    pair: str | None = None,
    dialect: str | None = None,
    ref: str | None = None,
    terms: tuple[str, ...] = (),
) -> dict[str, Any]:
    row: dict[str, Any] = {"id": id_, "category": category, "src": unicodedata.normalize("NFC", src), "checks": checks}
    if ref:
        row["ref"] = ref
    if pair:
        row["pair"] = pair
    if dialect:
        row["dialect"] = dialect
    if terms:
        row["terms"] = list(terms)
    row["review"] = "pending"
    return row


# --- Case: place nouns in locative / dative / ablative ---------------------------------------
# key: (noun regex, locative, dative, ablative, dative expectation override)
PLACES: dict[str, tuple[str, str, str, str, str | None]] = {
    "badi": (r"\bschool\b", "బడిలో", "బడికి", "బడి నుండి", None),
    "ooru": (r"\b(village|town|hometown|native place)\b", "ఊరిలో", "ఊరికి", "ఊరి నుండి", None),
    "patnam": (r"\b(town|city)\b", "పట్నంలో", "పట్నానికి", "పట్నం నుండి", None),
    "asupatri": (r"\bhospital\b", "ఆసుపత్రిలో", "ఆసుపత్రికి", "ఆసుపత్రి నుండి", None),
    "gudi": (r"\btemple\b", "గుడిలో", "గుడికి", "గుడి నుండి", None),
    "polam": (r"\b(field|farm)\b", "పొలంలో", "పొలానికి", "పొలం నుండి", None),
    "illu": (r"\b(house|home)\b", "ఇంట్లో", "ఇంటికి", "ఇంటి నుండి", r"\bto\b|\bhome\b"),  # "went home"
    "santha": (r"\b(market|fair|shandy)\b", "సంతలో", "సంతకి", "సంత నుండి", None),
}

COMITATIVE: dict[str, tuple[str, str]] = {  # "I came with ..."
    "amma": ("అమ్మతో", r"\b(mother|mom|mum|amma)\b"),
    "nanna": ("నాన్నతో", r"\b(father|dad|nanna)\b"),
    "snehitudu": ("స్నేహితుడితో", r"\bfriend\b"),
    "annayya": ("అన్నయ్యతో", r"\bbrother\b"),
    "pillalu": ("పిల్లలతో", r"\b(children|kids)\b"),
    "bharya": ("భార్యతో", r"\bwife\b"),
}

INSTRUMENTAL: list[tuple[str, str, str]] = [  # (id, sentence, noun regex)
    ("katti", "కత్తితో కూరగాయలు కోశాను", r"\bknife\b"),
    ("kodavali", "కొడవలితో పంట కోశారు", r"\bsickle\b"),
    ("pennu", "పెన్నుతో ఉత్తరం రాశాను", r"\bpen\b"),
    ("cheyyi", "చేతితో బట్టలు ఉతికాను", r"\bhands?\b"),
]

VEHICLE: list[tuple[str, str, str]] = [  # locative -లో used for "by bus"
    ("bus", "నేను బస్సులో ఊరికి వెళ్ళాను", r"\bbus\b"),
    ("railu", "మేము రైలులో వచ్చాము", r"\btrain\b"),
]

SURFACES: dict[str, tuple[str, str]] = {  # "The book is on the ..."
    "balla": ("బల్ల మీద", r"\btable\b"),
    "kurchi": ("కుర్చీ మీద", r"\bchair\b"),
    "mancham": ("మంచం మీద", r"\b(bed|cot)\b"),
    "nela": ("నేల మీద", r"\b(floor|ground)\b"),
    "pette": ("పెట్టె మీద", r"\bbox\b"),
}

GENITIVE: list[tuple[str, str, str]] = [
    ("raitu-bharya", "రైతు భార్య పొలానికి వెళ్ళింది", r"\bfarmer'?s\b|\bof the farmer\b"),
    ("badi-peru", "బడి పేరు నాకు తెలియదు", r"\bschool'?s\b|\bof the school\b|\bschool name\b"),
    ("ooru-sarpanch", "మా ఊరి సర్పంచ్ వచ్చాడు", r"\b(our|my) village'?s?\b|\bof (our|my) village\b"),
]

# --- Number --------------------------------------------------------------------------------
NUMBER: dict[str, tuple[str, str, str, str]] = {  # (singular te, plural te, sg en, pl en)
    "pustakam": ("పుస్తకం", "పుస్తకాలు", "book", "books"),
    "kalam": ("కలం", "కలాలు", "pen", "pens"),
    "chokka": ("చొక్కా", "చొక్కాలు", "shirt", "shirts"),
    "aavu": ("ఆవు", "ఆవులు", "cow", "cows"),
    "guddu": ("గుడ్డు", "గుడ్లు", "egg", "eggs"),
    "kurchi": ("కుర్చీ", "కుర్చీలు", "chair", "chairs"),
    "aratipandu": ("అరటిపండు", "అరటిపండ్లు", "banana", "bananas"),
    "ticket": ("టికెట్", "టికెట్లు", "ticket", "tickets"),
}

# --- Verbs: tense / aspect / polarity x person (pro-drop) -------------------------------------
VERBS: dict[str, dict[str, Any]] = {
    "go": {
        "obj": "ఊరికి",
        "en_past": r"\b(went|gone|left)\b",
        "en_base": r"\bgo(es|ing)?\b",
        "past": ("వెళ్ళాను", "వెళ్ళావు", "వెళ్ళాడు", "వెళ్ళింది", "వెళ్ళాము", "వెళ్ళారు"),
        "nonpast": ("వెళ్తాను", "వెళ్తావు", "వెళ్తాడు", "వెళ్తుంది", "వెళ్తాము", "వెళ్తారు"),
        "prog": ("వెళ్తున్నాను", "వెళ్తున్నావు", "వెళ్తున్నాడు", "వెళ్తోంది", "వెళ్తున్నాము", "వెళ్తున్నారు"),
        "neg": ("వెళ్ళను", "వెళ్ళవు", "వెళ్ళడు", "వెళ్ళదు", "వెళ్ళము", "వెళ్ళరు"),
        "negpast": "వెళ్ళలేదు",
    },
    "come": {
        "obj": "ఇక్కడికి",
        "en_past": r"\b(came|come|arrived)\b",
        "en_base": r"\bcom(e|es|ing)\b",
        "past": ("వచ్చాను", "వచ్చావు", "వచ్చాడు", "వచ్చింది", "వచ్చాము", "వచ్చారు"),
        "nonpast": ("వస్తాను", "వస్తావు", "వస్తాడు", "వస్తుంది", "వస్తాము", "వస్తారు"),
        "prog": ("వస్తున్నాను", "వస్తున్నావు", "వస్తున్నాడు", "వస్తోంది", "వస్తున్నాము", "వస్తున్నారు"),
        "neg": ("రాను", "రావు", "రాడు", "రాదు", "రాము", "రారు"),
        "negpast": "రాలేదు",
    },
    "eat": {
        "obj": "అన్నం",
        "en_past": r"\b(ate|eaten|had)\b",
        "en_base": r"\b(eat|eats|eating|have|has|having)\b",
        "past": ("తిన్నాను", "తిన్నావు", "తిన్నాడు", "తిన్నది", "తిన్నాము", "తిన్నారు"),
        "nonpast": ("తింటాను", "తింటావు", "తింటాడు", "తింటుంది", "తింటాము", "తింటారు"),
        "prog": ("తింటున్నాను", "తింటున్నావు", "తింటున్నాడు", "తింటోంది", "తింటున్నాము", "తింటున్నారు"),
        "neg": ("తినను", "తినవు", "తినడు", "తినదు", "తినము", "తినరు"),
        "negpast": "తినలేదు",
    },
    "watch": {
        "obj": "సినిమా",
        "en_past": r"\b(saw|seen|watched)\b",
        "en_base": r"\b(see|sees|seeing|watch|watches|watching)\b",
        "past": ("చూశాను", "చూశావు", "చూశాడు", "చూసింది", "చూశాము", "చూశారు"),
        "nonpast": ("చూస్తాను", "చూస్తావు", "చూస్తాడు", "చూస్తుంది", "చూస్తాము", "చూస్తారు"),
        "prog": ("చూస్తున్నాను", "చూస్తున్నావు", "చూస్తున్నాడు", "చూస్తోంది", "చూస్తున్నాము", "చూస్తున్నారు"),
        "neg": ("చూడను", "చూడవు", "చూడడు", "చూడదు", "చూడము", "చూడరు"),
        "negpast": "చూడలేదు",
    },
    "do": {
        "obj": "పని",
        "en_past": r"\b(did|done|worked|finished|completed)\b",
        "en_base": r"\b(do|does|doing|work|works|working)\b",
        "past": ("చేశాను", "చేశావు", "చేశాడు", "చేసింది", "చేశాము", "చేశారు"),
        "nonpast": ("చేస్తాను", "చేస్తావు", "చేస్తాడు", "చేస్తుంది", "చేస్తాము", "చేస్తారు"),
        "prog": ("చేస్తున్నాను", "చేస్తున్నావు", "చేస్తున్నాడు", "చేస్తోంది", "చేస్తున్నాము", "చేస్తున్నారు"),
        "neg": ("చేయను", "చేయవు", "చేయడు", "చేయదు", "చేయము", "చేయరు"),
        "negpast": "చేయలేదు",
    },
    "write": {
        "obj": "ఉత్తరం",
        "en_past": r"\b(wrote|written)\b",
        "en_base": r"\bwrit(e|es|ing)\b",
        "past": ("రాశాను", "రాశావు", "రాశాడు", "రాసింది", "రాశాము", "రాశారు"),
        "nonpast": ("రాస్తాను", "రాస్తావు", "రాస్తాడు", "రాస్తుంది", "రాస్తాము", "రాస్తారు"),
        "prog": ("రాస్తున్నాను", "రాస్తున్నావు", "రాస్తున్నాడు", "రాస్తోంది", "రాస్తున్నాము", "రాస్తున్నారు"),
        "neg": ("రాయను", "రాయవు", "రాయడు", "రాయదు", "రాయము", "రాయరు"),
        "negpast": "రాయలేదు",
    },
}

# --- Negation, clitics, sandhi, code-mixing, dialect ----------------------------------------
NEGATION: list[tuple[str, str, list[dict[str, Any]], str | None]] = [
    (
        "nobody-home",
        "ఇంట్లో ఎవరూ లేరు",
        [chk("polarity:neg", r"\b(nobody|no one|no-one|none|not anyone|isn't anyone)\b")],
        "neg-home",
    ),
    ("someone-home", "ఇంట్లో ఎవరో ఉన్నారు", [chk("indefinite:someone", r"\b(someone|somebody)\b", NEG)], "neg-home"),
    ("dont-know", "నాకు తెలియదు", [chk("polarity:neg", NEG), chk("lex:know", r"\b(know|idea)\b")], None),
    (
        "dont-go",
        "అక్కడికి వెళ్ళకు",
        [chk("mood:prohibitive", r"\b(don't|do not|never)\b"), chk("lex:go", r"\bgo\b")],
        "neg-imp",
    ),
    ("go-imp", "అక్కడికి వెళ్ళు", [chk("mood:imperative", r"\bgo\b", NEG)], "neg-imp"),
    ("no-water", "నీళ్ళు లేవు", [chk("polarity:neg", NEG), chk("lex:water", r"\bwater\b")], None),
    ("no-rain", "వర్షం పడలేదు", [chk("polarity:neg", PAST_NEG + r"|\bno rain\b"), chk("lex:rain", r"\brain")], None),
]

CLITICS: list[tuple[str, str, list[dict[str, Any]], str]] = [
    ("evaro", "ఎవరో వచ్చారు", [chk("clitic:indefinite", r"\b(someone|somebody)\b")], "cl-who"),
    ("evaru", "ఎవరు వచ్చారు", [chk("clitic:interrogative", r"\bwho\b")], "cl-who"),
    ("edo", "ఏదో జరిగింది", [chk("clitic:indefinite", r"\bsomething\b")], "cl-what"),
    ("emi", "ఏమి జరిగింది", [chk("clitic:interrogative", r"\bwhat\b")], "cl-what"),
    ("ekkado", "అది ఎక్కడో ఉంది", [chk("clitic:indefinite", r"\bsomewhere\b")], "cl-where"),
    ("ekkada", "అది ఎక్కడ ఉంది", [chk("clitic:interrogative", r"\bwhere\b")], "cl-where"),
    ("atanu-uu", "అతనూ వచ్చాడు", [chk("clitic:inclusive", r"\b(also|too|as well|even)\b")], "cl-also"),
    ("atanu", "అతను వచ్చాడు", [chk("clitic:none", r"\bhe\b", r"\b(also|too|as well)\b")], "cl-also"),
    ("nenuu", "నేనూ వస్తాను", [chk("clitic:inclusive", r"\b(also|too|as well|even)\b")], "cl-also-1"),
    ("nenu", "నేను వస్తాను", [chk("clitic:none", r"\bI\b", r"\b(also|too|as well)\b")], "cl-also-1"),
    ("ippude", "అతను ఇప్పుడే వచ్చాడు", [chk("clitic:emphatic", r"\b(just|right now|just now|only now)\b")], "cl-now"),
    ("ippudu", "అతను ఇప్పుడు వచ్చాడు", [chk("clitic:none", r"\bnow\b", r"\bjust\b")], "cl-now"),
    ("vachchava", "నువ్వు వచ్చావా", [chk("clitic:question", r"\b(did|have|are)\s+you\b|\?")], "cl-q"),
    ("vachchavu", "నువ్వు వచ్చావు", [chk("clitic:none", r"\byou\b", r"\?")], "cl-q"),
    ("vastada", "అతను వస్తాడా", [chk("clitic:question", r"\b(will|would|is|does)\s+he\b|\?")], "cl-q3"),
    ("vastadu", "అతను వస్తాడు", [chk("clitic:none", r"\bhe\b", r"\?")], "cl-q3"),
]

SANDHI: list[tuple[str, str, list[dict[str, Any]]]] = [
    ("oorikellanu", "ఊరికెళ్ళాను", [chk("person:1sg", PERSON["1sg"]), chk("tense:past", r"\b(went|gone)\b")]),
    ("intikochchadu", "ఇంటికొచ్చాడు", [chk("person:3sg.m", PERSON["3sg.m"]), chk("lex:home", r"\b(home|house)\b")]),
    ("adenti", "అదేంటి", [chk("wh:what", r"\bwhat\b")]),
    ("idekkadundi", "ఇదెక్కడుంది", [chk("wh:where", r"\bwhere\b")]),
    ("vadevadu", "వాడెవడు", [chk("wh:who", r"\bwho\b")]),
    ("cheppanuga", "చెప్పానుగా", [chk("lex:told", r"\b(told|said|say)\b")]),
    (
        "raledanta",
        "రాలేదంట",
        [
            chk("polarity:neg", PAST_NEG),
            chk("evidential:reported", r"\b(said|say|says|apparently|heard|seems|reportedly|told)\b"),
        ],
    ),
    ("vellipoyadu", "వెళ్ళిపోయాడు", [chk("lex:left", r"\b(left|went away|gone|went)\b")]),
    (
        "chesesanu",
        "పని చేసేశాను",
        [chk("person:1sg", PERSON["1sg"]), chk("aspect:completive", r"\b(done|did|finished|completed)\b")],
    ),
    (
        "tinesindi",
        "అన్నం తినేసింది",
        [chk("person:3sg.nm", PERSON["3sg.nm"]), chk("tense:past", r"\b(ate|eaten|finished|had)\b")],
    ),
    ("emantunnavu", "ఏమంటున్నావు", [chk("wh:what", r"\bwhat\b"), chk("aspect:progressive", PROG + r"|\bmean\b")]),
    ("endukochchavu", "ఎందుకొచ్చావు", [chk("wh:why", r"\bwhy\b"), chk("lex:come", r"\b(come|came)\b")]),
    ("panaipoyindi", "పనైపోయింది", [chk("aspect:completive", r"\b(done|over|finished|complete|completed)\b")]),
    ("nakardham", "నాకర్థం కాలేదు", [chk("polarity:neg", NEG), chk("lex:understand", r"\bunderst(an|oo)d\b")]),
    ("ekkadikeltunnaru", "మీరెక్కడికెళ్తున్నారు", [chk("wh:where", r"\bwhere\b"), chk("aspect:progressive", PROG)]),
]

CODEMIX: list[tuple[str, str, list[dict[str, Any]], str | None]] = [
    ("bank-u", "నేను బ్యాంకులో పని చేస్తాను", [chk("lex:bank", r"\bbank\b"), chk("case:locative", IN)], "cm-bank"),
    ("bank-zwnj", "నేను బ్యాంక్‌లో పని చేస్తాను", [chk("lex:bank", r"\bbank\b"), chk("case:locative", IN)], "cm-bank"),
    ("office-u", "అతను ఆఫీసుకి వెళ్ళాడు", [chk("lex:office", r"\boffice\b"), chk("case:dative", TO)], "cm-office"),
    ("office-zwnj", "అతను ఆఫీస్‌కి వెళ్ళాడు", [chk("lex:office", r"\boffice\b"), chk("case:dative", TO)], "cm-office"),
    ("phone", "ఫోన్‌లో మాట్లాడాను", [chk("lex:phone", r"\b(phone|call)\b"), chk("case:locative", r"\b(on|over|by)\b")], None),
    ("doctor", "డాక్టర్ దగ్గరికి వెళ్ళాను", [chk("lex:doctor", r"\bdoctor\b"), chk("case:dative", TO)], None),
    ("tractor", "ట్రాక్టర్‌తో దున్నాము", [chk("lex:tractor", r"\btractor\b"), chk("case:instrumental", WITH)], None),
    (
        "loan",
        "లోన్ కోసం బ్యాంకుకి వెళ్ళాను",
        [chk("lex:loan", r"\bloan\b"), chk("case:dative", TO), chk("case:benefactive", r"\bfor\b")],
        None,
    ),
    ("market", "మార్కెట్లో టమాటా ధర పెరిగింది", [chk("lex:market", r"\bmarket\b"), chk("case:locative", IN)], None),
    (
        "mobile",
        "నా మొబైల్‌కి మెసేజ్ వచ్చింది",
        [chk("lex:message", r"\b(message|text|sms)\b"), chk("lex:mobile", r"\b(mobile|phone)\b")],
        None,
    ),
    ("tickets", "టికెట్లు బుక్ చేశాను", [chk("number:plural", r"\btickets\b"), chk("tense:past", r"\bbooked\b")], None),
    (
        "school-fee",
        "స్కూల్లో ఫీజు కట్టాను",
        [chk("lex:school", r"\bschool\b"), chk("lex:fee", r"\bfees?\b"), chk("tense:past", r"\bpaid\b")],
        None,
    ),
    ("files", "ఫైల్స్ పంపించాను", [chk("number:plural", r"\bfiles\b"), chk("tense:past", r"\bsent\b")], None),
    ("latin-bank", "నేను bank కి వెళ్ళాను", [chk("lex:bank", r"\bbank\b"), chk("case:dative", TO)], "cm-latin"),
    (
        "latin-meeting",
        "నేను meeting లో ఉన్నాను",
        [chk("lex:meeting", r"\bmeeting\b"), chk("case:locative", IN)],
        "cm-latin",
    ),
    (
        "latin-office",
        "officeకి వెళ్ళాలి",
        [chk("lex:office", r"\boffice\b"), chk("mood:obligation", r"\b(have to|has to|need to|must|should|got to)\b")],
        "cm-latin",
    ),
]

# (set id, checks, {dialect: sentence}). D1 Central/Coastal, D2 Southern (Rayalaseema),
# D3 Telangana, D4 Uttarandhra.
DIALECT: list[tuple[str, list[dict[str, Any]], dict[str, str]]] = [
    (
        "came",
        [chk("person:3sg.m", PERSON["3sg.m"]), chk("tense:past", r"\b(came|come|arrived|returned)\b")],
        {"D1": "అతను నిన్న వచ్చాడు", "D2": "అతను నిన్న వచ్చినాడు", "D3": "అతను నిన్న వచ్చిండు"},
    ),
    (
        "went",
        [chk("person:3sg.m", PERSON["3sg.m"]), chk("tense:past", r"\b(went|gone|left)\b")],
        {"D1": "అతను ఊరికి వెళ్ళాడు", "D2": "అతను ఊరికి పోయినాడు", "D3": "అతను ఊరికి పోయిండు"},
    ),
    (
        "did",
        [chk("person:3sg.m", PERSON["3sg.m"]), chk("tense:past", r"\b(did|done|worked|finished|completed)\b")],
        {"D1": "అతను పని చేశాడు", "D2": "అతను పని చేసినాడు", "D3": "అతను పని చేసిండు"},
    ),
    ("what", [chk("wh:what", r"\bwhat\b")], {"D1": "ఇది ఏంటి", "D3": "ఇది ఏంది", "D4": "ఇది ఏటి"}),
    ("how", [chk("wh:how", r"\bhow\b")], {"D1": "నువ్వు ఎలా ఉన్నావు", "D3": "నువ్వు ఎట్లున్నవ్"}),
    (
        "doing",
        [chk("wh:what", r"\bwhat\b"), chk("aspect:progressive", PROG)],
        {"D1": "నువ్వు ఏం చేస్తున్నావు", "D4": "నువ్వు ఏటి సేత్తన్నావు"},
    ),
    (
        "alot",
        [chk("quant:much", r"\b(a lot|lots|much|plenty|many)\b"), chk("lex:work", r"\bwork\b")],
        {"D1": "చాలా పని ఉంది", "D3": "మస్తు పని ఉంది"},
    ),
    (
        "little",
        [chk("quant:little", r"\b(little|bit|moment|minute|second|while)\b"), chk("lex:wait", r"\bwait\b")],
        {"D1": "కొంచెం ఆగు", "D3": "జెర ఆగు"},
    ),
    (
        "thisway",
        [chk("manner:this", r"\b(like this|this way|in this way|thus|like that)\b")],
        {"D1": "ఇలా చేయి", "D3": "గిట్ల చెయ్యి"},
    ),
]

# --- Glossary probes (E2) ------------------------------------------------------------------
GLOSSARY_TSV = """# Probe glossary for experiment E2 (suffix modes). Generated by tools/make_probes.py.
# source_te<TAB>target_en<TAB>target_hi<TAB>kind[<TAB>variants]
వరి\tpaddy\tधान\tterm
పత్తి\tcotton\tकपास\tterm
ఎరువు\tfertilizer\tउर्वरक\tterm
పొలం\tfield\tखेत\tterm
విత్తనం\tseed\tबीज\tterm
పురుగుమందు\tpesticide\tकीटनाशक\tterm
ట్రాక్టర్\ttractor\tट्रैक्टर\tterm
మార్కెట్\tmarket\tबाज़ार\tterm
బ్యాంకు\tbank\tबैंक\tterm\tబ్యాంక్
రుణం\tloan\tऋण\tterm
"""

# (id, sentence, terms, checks, reference translation)
GLOSSARY: list[tuple[str, str, tuple[str, ...], list[dict[str, Any]], str]] = [
    (
        "vari-loc",
        "వరిలో పురుగులు కనిపించాయి",
        ("paddy",),
        [chk("case:locative", r"\b(in|on|among)\b")],
        "Pests were seen in the paddy.",
    ),
    (
        "vari-acc",
        "వరిని కోశారు",
        ("paddy",),
        [chk("lex:harvest", r"\b(harvest|harvested|cut|reaped)\b")],
        "They harvested the paddy.",
    ),
    (
        "vari-polam-loc",
        "వరి పొలాల్లో నీరు నిలిచింది",
        ("paddy", "field"),
        [chk("case:locative", IN)],
        "Water has stagnated in the paddy fields.",
    ),
    ("patti-abl", "పత్తి నుండి నూనె తీస్తారు", ("cotton",), [chk("case:ablative", FROM)], "Oil is extracted from cotton."),
    ("patti-acc", "పత్తిని అమ్మాను", ("cotton",), [chk("lex:sold", r"\bsold\b")], "I sold the cotton."),
    (
        "eruvu-ins",
        "ఎరువుతో పంట బాగా పెరిగింది",
        ("fertilizer",),
        [chk("case:instrumental", r"\b(with|by|using|because of|thanks to)\b")],
        "The crop grew well with fertilizer.",
    ),
    (
        "eruvu-dat",
        "ఎరువు కోసం మార్కెట్‌కి వెళ్ళాను",
        ("fertilizer", "market"),
        [chk("case:dative", TO), chk("case:benefactive", r"\bfor\b")],
        "I went to the market for fertilizer.",
    ),
    ("polam-loc", "పొలంలో నీళ్ళు నిలిచాయి", ("field",), [chk("case:locative", IN)], "Water stagnated in the field."),
    ("polam-dat", "పొలానికి వెళ్ళాను", ("field",), [chk("case:dative", TO)], "I went to the field."),
    ("polam-abl", "పొలం నుండి ఇంటికి వచ్చాను", ("field",), [chk("case:ablative", FROM)], "I came home from the field."),
    (
        "polam-pl-loc",
        "పొలాల్లో పని చేస్తున్నారు",
        ("field",),
        [chk("case:locative", IN), chk("number:plural", r"\bfields\b")],
        "They are working in the fields.",
    ),
    ("vittanam-pl", "విత్తనాలు నాటాము", ("seed",), [chk("number:plural", r"\bseeds\b")], "We sowed the seeds."),
    (
        "vittanam-ins",
        "కొత్త విత్తనంతో దిగుబడి పెరిగింది",
        ("seed",),
        [chk("case:instrumental", r"\b(with|by|using|because of|thanks to)\b")],
        "The yield increased with the new seed.",
    ),
    (
        "purugu-ins",
        "పురుగుమందుతో పురుగులను చంపారు",
        ("pesticide",),
        [chk("case:instrumental", WITH)],
        "They killed the pests with pesticide.",
    ),
    (
        "purugu-loc",
        "పురుగుమందులో నీళ్ళు కలిపాను",
        ("pesticide",),
        [chk("case:locative", r"\b(in|into|with)\b")],
        "I mixed water into the pesticide.",
    ),
    ("tractor-ins", "ట్రాక్టర్‌తో దున్నాము", ("tractor",), [chk("case:instrumental", WITH)], "We ploughed with a tractor."),
    (
        "tractor-loc",
        "ట్రాక్టర్‌లో ఎరువు తెచ్చాము",
        ("tractor", "fertilizer"),
        [chk("case:locative", r"\b(in|on|by)\b")],
        "We brought fertilizer in the tractor.",
    ),
    ("market-loc", "మార్కెట్లో ధరలు పడిపోయాయి", ("market",), [chk("case:locative", IN)], "Prices fell in the market."),
    (
        "market-abl",
        "మార్కెట్ నుండి విత్తనాలు తెచ్చాను",
        ("market", "seed"),
        [chk("case:ablative", FROM), chk("number:plural", r"\bseeds\b")],
        "I brought seeds from the market.",
    ),
    (
        "bank-abl",
        "బ్యాంకు నుండి రుణం తీసుకున్నాను",
        ("bank", "loan"),
        [chk("case:ablative", FROM)],
        "I took a loan from the bank.",
    ),
    ("bank-dat", "బ్యాంకుకి వెళ్ళాను", ("bank",), [chk("case:dative", TO)], "I went to the bank."),
    ("bank-loc-zwnj", "బ్యాంక్‌లో ఖాతా తెరిచాను", ("bank",), [chk("case:locative", IN)], "I opened an account in the bank."),
    (
        "runam-ins",
        "రుణంతో ట్రాక్టర్ కొన్నాను",
        ("loan", "tractor"),
        [chk("case:instrumental", r"\b(with|using|by|from)\b")],
        "I bought a tractor with the loan.",
    ),
    (
        "runam-dat",
        "రుణానికి వడ్డీ ఎక్కువ",
        ("loan",),
        [chk("case:dative", r"\b(on|for|of)\b")],
        "The interest on the loan is high.",
    ),
]


def build_morph() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, (noun, loc, dat, abl, dat_re) in PLACES.items():
        pair = f"case-{key}"
        lex = chk("lex:noun", noun)
        rows.append(item(f"case-loc-{key}", "case", f"అతను {loc} ఉన్నాడు", [chk("case:locative", IN), lex], pair=pair))
        rows.append(
            item(f"case-dat-{key}", "case", f"అతను {dat} వెళ్ళాడు", [chk("case:dative", dat_re or TO), lex], pair=pair)
        )
        rows.append(item(f"case-abl-{key}", "case", f"అతను {abl} వచ్చాడు", [chk("case:ablative", FROM), lex], pair=pair))
    for key, (form, noun) in COMITATIVE.items():
        rows.append(
            item(
                f"case-com-{key}",
                "case",
                f"నేను {form} వచ్చాను",
                [chk("case:comitative", r"\bwith\b"), chk("lex:noun", noun)],
            )
        )
    for key, sent, noun in INSTRUMENTAL:
        rows.append(item(f"case-ins-{key}", "case", sent, [chk("case:instrumental", WITH), chk("lex:noun", noun)]))
    for key, sent, noun in VEHICLE:
        rows.append(
            item(f"case-veh-{key}", "case", sent, [chk("case:vehicle", r"\b(by|in|on)\b"), chk("lex:noun", noun)])
        )
    for key, (pp, noun) in SURFACES.items():
        rows.append(
            item(f"case-sup-{key}", "case", f"పుస్తకం {pp} ఉంది", [chk("case:superessive", ON), chk("lex:noun", noun)])
        )
    for key, sent, pattern in GENITIVE:
        rows.append(item(f"case-gen-{key}", "case", sent, [chk("case:genitive", pattern)]))
    for key, (sg, pl, en_sg, en_pl) in NUMBER.items():
        pair = f"num-{key}"
        rows.append(
            item(
                f"num-sg-{key}",
                "number",
                f"నేను {sg} కొన్నాను",
                [chk("number:singular", rf"\b{en_sg}\b", rf"\b{en_pl}\b")],
                pair=pair,
            )
        )
        rows.append(
            item(f"num-pl-{key}", "number", f"నేను {pl} కొన్నాను", [chk("number:plural", rf"\b{en_pl}\b")], pair=pair)
        )
    for verb, v in VERBS.items():
        past_re, base_re = v["en_past"], v["en_base"]
        for i, person in enumerate(PERSONS):
            pair = f"verb-{verb}-{person}"
            pc = chk(f"person:{person}", PERSON[person])
            aff = chk("polarity:aff", forbid=NEG)
            rows.append(
                item(
                    f"verb-past-{verb}-{person}",
                    "verb:past",
                    f"{v['obj']} {v['past'][i]}",
                    [pc, chk("tense:past", past_re, FUT), aff],
                    pair=pair,
                )
            )
            rows.append(
                item(
                    f"verb-nonpast-{verb}-{person}",
                    "verb:nonpast",
                    f"{v['obj']} {v['nonpast'][i]}",
                    [pc, chk("tense:nonpast", f"{FUT}|{base_re}", past_re), aff],
                    pair=pair,
                )
            )
            rows.append(
                item(
                    f"verb-prog-{verb}-{person}",
                    "verb:progressive",
                    f"{v['obj']} {v['prog'][i]}",
                    [pc, chk("aspect:progressive", PROG, r"\b(was|were)\b"), aff],
                    pair=pair,
                )
            )
            rows.append(
                item(
                    f"verb-neg-{verb}-{person}",
                    "verb:negative",
                    f"{v['obj']} {v['neg'][i]}",
                    [pc, chk("polarity:neg", NEG), chk("tense:nonpast", None, past_re + r"|\bdid\b|\bdidn't\b")],
                    pair=pair,
                )
            )
        for person in ("1sg", "3sg.nm"):
            rows.append(
                item(
                    f"verb-negpast-{verb}-{person}",
                    "verb:negative-past",
                    f"{PRONOUN[person]} {v['obj']} {v['negpast']}",
                    [chk(f"person:{person}", PERSON[person]), chk("polarity:neg", PAST_NEG)],
                )
            )
    for key, sent, checks, pair in NEGATION:
        rows.append(item(f"neg-{key}", "negation", sent, checks, pair=pair))
    for key, sent, checks, pair in CLITICS:
        rows.append(item(f"clitic-{key}", "clitic", sent, checks, pair=pair))
    for key, sent, checks in SANDHI:
        rows.append(item(f"sandhi-{key}", "sandhi", sent, checks))
    for key, sent, checks, pair in CODEMIX:
        rows.append(item(f"cm-{key}", "codemix", sent, checks, pair=pair))
    for key, checks, forms in DIALECT:
        for dialect, sent in forms.items():
            rows.append(item(f"dial-{key}-{dialect}", "dialect", sent, checks, pair=f"dial-{key}", dialect=dialect))
    return rows


def build_glossary() -> list[dict[str, Any]]:
    return [
        item(f"gl-{key}", "glossary", sent, checks, ref=ref, terms=terms) for key, sent, terms, checks, ref in GLOSSARY
    ]


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    _write(OUT / "morph_te.jsonl", build_morph())
    _write(OUT / "glossary_te.jsonl", build_glossary())
    (ROOT / "glossaries" / "probe_terms.tsv").write_text(GLOSSARY_TSV, encoding="utf-8")
    print(f"morph: {len(build_morph())} items, glossary: {len(build_glossary())} items -> {OUT}")


if __name__ == "__main__":
    main()
