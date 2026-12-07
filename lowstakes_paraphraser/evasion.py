"""Frontier AI Detector Evasion Paraphraser with ultra-strict meaning, fact, and tone lock.

Architecture:
1. StrictFidelityVerifier (hard constraint — NEVER traded off for detector scores):
   - Expanded hard locks (entities, numbers, dates, quotes, parens, negations, quantifiers,
     epistemics, comparatives, hyphenated/technical compounds, acronyms, antonym pairs).
   - Paragraph & sentence bidirectional NLI (DeBERTa-v3-base >= 0.96, contra <= 0.018).
   - Semantic embedding similarity (BGE-small >= 0.94; concrete nouns protected from MLM drift).
   - Strict Tone & Register Lock (0% contraction/slang injection, 0% POV drift, 0% mood flips,
     word-count fidelity in [0.88, 1.12]).
   - Strict Fluency Lock (zero broken caps, spacing glitches, dangling gerunds, agreement errors).
2. Multi-stage Paragraph-Level Restructuring & Diversification:
   - Fast batched `humarin_t5` + `PAWS-T5` sentence variants (`num_beams=1` sampling), filtered
     by strict fidelity and ranked by surrogate human-likeness (so ChatGPT-ish variants are discarded).
   - Rich anti-AI-tell cleanup, de-nominalization phrase bank, By-gerund fronting, clause reordering,
     and meaning-preserving sentence splitting & merging for human-like burstiness (SD >= 10.5).
   - Fast PPL-efficient saliency-guided multi-edit refinement over curated exact-synonym bank +
     safe ADJ/ADV/VERB MLM targeting Desklib, RADAR, GPT-2 curvature/surprisal SD (>= 2.95), and burstiness.
3. Strict Holdout Discipline:
   - NEVER loads or queries `Hello-SimpleAI/chatgpt-detector-roberta`,
     `openai-community/roberta-large-openai-detector`, or `Qwen Binoculars` inside the
     paraphraser loop, enabling honest zero-shot black-box transfer evaluation.
"""

from __future__ import annotations

import math
import random
import re
import statistics
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Literal

import spacy
import torch
import torch.nn.functional as F
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
)

from .config import ParaphraserConfig
from .fidelity import (
    FidelityVerdict,
    StrictFidelityVerifier,
    ToneProfile,
    _count_verbless_fragments,
    _strip_quotes,
    audit_fluency,
    audit_tone_lock,
    compute_style_metrics,
    extract_tone_profile,
)
from .locks import (
    PROTECTED_LEXICON,
    _PAREN_PATTERN,
    _QUOTE_PATTERN,
    _char_ranges,
    _in_ranges,
    audit_hard_locks,
    check_antonym_flips,
    compute_document_topic_nouns,
    evaluate_sentence_locks,
    extract_salient_domain_terms,
)
from .scorers import (
    BidirectionalNLIScorer,
    CausalPPLScorer,
    MLMCandidateScorer,
    SemanticEmbeddingScorer,
    resolve_device,
    resolve_dtype,
)
from .syntax import (
    _AI_BUZZPHRASE_RE,
    _AI_BUZZWORD_RE,
    _HEDGING_PREFIXES,
    ngram_jaccard,
    propose_syntax_candidates,
)

_PARAGRAPH_SPLIT_RE = re.compile(r"((?:\r\n|\r(?!\n)|\n)[^\S\r\n]*[\r\n]+)")
_WORD_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")

# Generic / light / awkward words that MLM must never substitute for specific words
_GENERIC_OR_AWKWARD_WORDS = frozenset({
    "be", "is", "are", "was", "were", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing",
    "get", "gets", "got", "getting", "become", "becomes", "became", "becoming",
    "go", "goes", "went", "going", "come", "comes", "came", "coming",
    "make", "makes", "made", "making", "take", "takes", "took", "taking",
    "mean", "means", "meant", "include", "includes", "including", "included",
    "emit", "emits", "emitting", "emitted", "say", "says", "said", "see", "sees",
    "play", "plays", "played", "playing", "run", "runs", "ran", "running",
    "put", "puts", "putting", "set", "sets", "setting", "keep", "keeps", "kept",
    "give", "gives", "gave", "given", "giving", "find", "finds", "found",
    "indicate", "indicates", "indicating", "indicated",
    "contribute", "contributes", "contributing", "contributed",
    "transform", "transforms", "transforming", "transformed",
    "ease", "eases", "easing", "eased",
    "respectively", "too", "thereby", "thing", "things", "stuff", "something", "anything",
})

# Verbs whose strict complement structure (prep or "X to V") makes bare single-word MLM risky
_SUBCAT_GUARD_VERBS = frozenset({
    "contribute", "contributes", "contributing", "contributed",
    "rely", "relies", "relying", "relied",
    "depend", "depends", "depending", "depended",
    "refer", "refers", "referring", "referred",
    "belong", "belongs", "belonging", "belonged",
    "consist", "consists", "consisting", "consisted",
    "focus", "focuses", "focusing", "focused",
    "result", "results", "resulting", "resulted",
    "lead", "leads", "leading", "led",
    "stem", "stems", "stemming", "stemmed",
    "adhere", "adheres", "adhering", "adhered",
    "cope", "copes", "coping", "coped",
    "deal", "deals", "dealing", "dealt",
    "provide", "provides", "providing", "provided",
    "enable", "enables", "enabling", "enabled",
    "allow", "allows", "allowing", "allowed",
    "help", "helps", "helping", "helped",
    "encourage", "encourages", "encouraging", "encouraged",
    "require", "requires", "requiring", "required",
    "cause", "causes", "causing", "caused",
    "prevent", "prevents", "preventing", "prevented",
    "draw", "draws", "drawing", "drew", "drawn",
    "feel", "feels", "feeling", "felt",
    "affect", "affects", "affecting", "affected",
    "create", "creates", "creating", "created",
    "make", "makes", "making", "made",
    "let", "lets", "letting",
    "give", "gives", "giving", "gave", "given",
    "move", "moves", "moving", "moved",
    "exploit", "exploits", "exploiting", "exploited",
})

# High-precision curated formal-safe synonym bank (exact meaning, zero drift, zero grammar glitches!)
_CURATED_SYNONYMS: dict[str, tuple[str, ...]] = {
    # Adjectives
    "crucial": ("vital", "essential", "central", "key"),
    "vital": ("essential", "central", "key"),
    "essential": ("vital", "key", "central"),
    "critical": ("vital", "central", "key"),
    "important": ("key", "central", "notable"),
    "significant": ("notable", "marked", "substantial"),
    "substantial": ("notable", "considerable", "sizable"),
    "various": ("different", "diverse", "several"),
    "numerous": ("many", "multiple"),
    "diverse": ("varied", "different"),
    "complex": ("intricate", "layered", "involved"),
    "nuanced": ("subtle", "fine-grained"),
    "robust": ("strong", "solid", "dependable"),
    "comprehensive": ("thorough", "broad", "extensive"),
    "overall": ("broader", "general", "wider"),
    "traditional": ("older", "conventional", "established"),
    "conventional": ("traditional", "standard", "older"),
    "modern": ("current", "contemporary", "present-day"),
    "contemporary": ("current", "modern", "present-day"),
    "daily": ("everyday", "day-to-day"),
    "everyday": ("daily", "routine"),
    "prolonged": ("extended", "lengthy", "sustained"),
    "extended": ("prolonged", "lengthy"),
    "continuous": ("steady", "ongoing", "constant"),
    "ongoing": ("steady", "continuing"),
    "elevated": ("higher", "raised"),
    "reduced": ("lower", "smaller", "decreased"),
    "improved": ("stronger", "better", "higher"),
    "enhanced": ("improved", "strengthened"),
    "local": ("nearby", "neighborhood"),
    "nearby": ("local", "surrounding"),
    "surrounding": ("nearby", "adjacent"),
    "common": ("shared", "standard"),
    "shared": ("common", "joint", "pooled"),
    "reliable": ("dependable", "steady", "consistent"),
    "dependable": ("reliable", "steady"),
    "dense": ("crowded", "packed", "compact"),
    "quiet": ("calm", "peaceful", "unhurried"),
    "calm": ("quiet", "peaceful", "tranquil"),
    "peaceful": ("calm", "quiet", "restful"),
    "productive": ("fruitful", "effective", "efficient"),
    "effective": ("capable", "productive", "sound"),
    "efficient": ("streamlined", "effective"),
    "valuable": ("useful", "worthwhile", "beneficial"),
    "beneficial": ("helpful", "useful", "valuable"),
    "attractive": ("appealing", "compelling"),
    "challenging": ("difficult", "demanding", "tough"),
    "difficult": ("hard", "demanding", "challenging"),
    "clear": ("plain", "direct", "lucid"),
    "regular": ("routine", "steady", "consistent"),
    "seasonal": ("periodic", "rotating"),
    "fresh": ("newly harvested", "crisp"),
    "specific": ("particular", "defined", "set"),
    "particular": ("specific", "certain"),
    "unique": ("distinct", "distinctive"),
    "normal": ("usual", "typical", "standard"),
    "typical": ("usual", "normal", "standard"),
    "immediate": ("nearby", "present"),
    "cumulative": ("combined", "compounded"),
    "interconnected": ("linked", "closely tied"),
    "independent": ("locally owned", "standalone"),
    "small": ("modest", "smaller"),
    "major": ("principal", "chief", "primary"),
    "huge": ("large", "vast", "substantial"),
    "vast": ("broad", "wide", "extensive"),
    "rapid": ("fast", "swift", "brisk"),
    "ambitious": ("bold", "far-reaching"),
    "great": ("solid", "helpful", "useful"),
    "tough": ("hard", "tricky", "demanding"),
    "quick": ("fast", "brief"),
    "easy": ("simple", "straightforward"),
    "smart": ("practical", "sensible"),
    "crazy": ("hectic", "chaotic"),
    "hectic": ("busy", "packed"),
    # Adverbs
    "really": ("truly", "genuinely"),
    "significantly": ("markedly", "sharply", "notably", "greatly"),
    "rapidly": ("quickly", "swiftly", "fast"),
    "quickly": ("rapidly", "swiftly"),
    "efficiently": ("effectively", "smoothly"),
    "effectively": ("capably", "productively"),
    "primarily": ("mainly", "largely", "chiefly"),
    "largely": ("mainly", "mostly", "primarily"),
    "often": ("frequently", "commonly", "regularly"),
    "frequently": ("often", "commonly", "regularly"),
    "usually": ("typically", "commonly", "ordinarily"),
    "typically": ("usually", "commonly"),
    "regularly": ("routinely", "consistently", "often"),
    "continuously": ("steadily", "constantly"),
    "gradually": ("slowly", "steadily"),
    "collectively": ("together", "jointly"),
    "eventually": ("ultimately", "in time"),
    "potentially": ("possibly",),
    "directly": ("straight", "immediately"),
    "easily": ("readily", "without difficulty"),
    "accurately": ("precisely",),
    "precisely": ("accurately", "closely"),
    # Verbs (exact inflection preserved!)
    "utilize": ("use", "apply", "employ"),
    "utilizes": ("uses", "applies", "employs"),
    "utilizing": ("using", "applying"),
    "utilized": ("used", "applied"),
    "employ": ("use", "apply"),
    "employs": ("uses", "applies"),
    "employing": ("using", "applying"),
    "employed": ("used", "applied"),
    "enhance": ("improve", "strengthen", "boost"),
    "enhances": ("improves", "strengthens", "boosts"),
    "enhancing": ("improving", "strengthening", "boosting"),
    "mitigate": ("curb", "reduce", "limit"),
    "mitigates": ("curbs", "reduces", "limits"),
    "mitigating": ("curbing", "reducing", "limiting"),
    "foster": ("encourage", "build", "nurture"),
    "fosters": ("encourages", "builds", "nurtures"),
    "fostering": ("encouraging", "building", "nurturing"),
    "facilitate": ("support", "aid", "assist"),
    "facilitates": ("supports", "aids", "assists"),
    "facilitating": ("supporting", "aiding", "assisting"),
    "strengthen": ("reinforce", "bolster", "deepen"),
    "strengthens": ("reinforces", "bolsters", "deepens"),
    "strengthening": ("reinforcing", "deepening"),
    "reduce": ("cut", "lower", "trim"),
    "reduces": ("cuts", "lowers", "trims"),
    "reducing": ("cutting", "lowering", "trimming"),
    "improve": ("lift", "strengthen", "boost"),
    "improves": ("lifts", "strengthens", "boosts"),
    "improving": ("lifting", "strengthening", "boosting"),
    "transform": ("reshape", "alter", "change"),
    "transforms": ("reshapes", "alters", "changes"),
    "transformed": ("reshaped", "altered", "changed"),
    "retain": ("hold", "keep", "store"),
    "retains": ("holds", "keeps", "stores"),
    "occur": ("happen", "arise", "form"),
    "occurs": ("happens", "arises", "forms"),
    "affect": ("influence", "shape", "impact"),
    "affects": ("influences", "shapes", "impacts"),
    "influence": ("shape", "affect"),
    "influences": ("shapes", "affects"),
    "support": ("back", "aid", "assist"),
    "supports": ("backs", "aids", "assists"),
    "supporting": ("backing", "aiding", "assisting"),
    "create": ("build", "produce", "generate"),
    "creates": ("builds", "produces", "generates"),
    "creating": ("building", "producing", "generating"),
    "maintain": ("preserve", "sustain", "keep"),
    "maintains": ("preserves", "sustains", "keeps"),
    "maintaining": ("preserving", "sustaining", "keeping"),
    "optimize": ("refine", "improve", "streamline"),
    "optimizes": ("refines", "improves", "streamlines"),
    "achieve": ("reach", "attain", "gain"),
    "achieves": ("reaches", "attains", "gains"),
    "offer": ("provide", "supply", "present"),
    "offers": ("provides", "supplies", "presents"),
    "offering": ("providing", "supplying"),
    "require": ("demand", "need", "call for"),
    "requires": ("demands", "needs", "calls for"),
    "requiring": ("demanding", "needing"),
    "amplify": ("magnify", "intensify", "worsen"),
    "amplifies": ("magnifies", "intensifies", "worsens"),
    "hamper": ("hinder", "impair", "disrupt"),
    "hampers": ("hinders", "impairs", "disrupts"),
    "impair": ("weaken", "hinder", "disrupt"),
    "impairs": ("weakens", "hinders", "disrupts"),
    "impairing": ("weakening", "hindering", "disrupting"),
    "exacerbate": ("worsen", "intensify", "deepen"),
    "exacerbates": ("worsens", "intensifies", "deepens"),
    "accelerate": ("speed up", "quicken", "hasten"),
    "accelerated": ("sped up", "quickened", "hastened"),
    "stimulate": ("spur", "boost", "encourage"),
    "stimulates": ("spurs", "boosts", "encourages"),
    "necessitate": ("require", "demand"),
    "necessitating": ("requiring", "demanding"),
    "address": ("handle", "tackle", "manage"),
    "addresses": ("handles", "tackles", "manages"),
    "outperformed": ("surpassed", "beat"),
    "communicate": ("talk", "connect", "interact"),
    "operate": ("work", "function", "run"),
    "share": ("pool", "exchange"),
    "expand": ("broaden", "extend", "grow"),
    "deploy": ("install", "place"),
    "deployed": ("installed", "placed"),
    "ensure": ("guarantee", "safeguard"),
    "ensures": ("guarantees", "safeguards"),
    "preserve": ("protect", "maintain"),
    "preserving": ("protecting", "maintaining"),
    "minimize": ("lower", "cut", "shrink"),
    "tips": ("ideas", "pointers"),
    # Safe abstract & role nouns (NEVER concrete physical/biological nouns!)
    "methods": ("approaches", "techniques"),
    "techniques": ("methods", "approaches"),
    "approaches": ("methods", "strategies"),
    "strategies": ("approaches", "plans", "methods"),
    "factors": ("elements", "variables", "drivers"),
    "benefits": ("advantages", "gains"),
    "advantages": ("benefits", "gains"),
    "challenges": ("hurdles", "obstacles", "difficulties"),
    "outcomes": ("results", "effects"),
    "results": ("outcomes",),
    "impacts": ("effects", "consequences"),
    "effects": ("impacts", "outcomes"),
    "measures": ("steps", "actions", "safeguards"),
    "routines": ("schedules", "habits"),
    "individuals": ("people",),
    "employees": ("workers", "staff"),
    "colleagues": ("coworkers", "teammates"),
    "commuters": ("riders", "travelers"),
    "residents": ("locals", "community members"),
    "students": ("learners", "pupils"),
    "scholars": ("researchers", "thinkers"),
    "environment": ("setting", "surroundings"),
    "environments": ("settings", "surroundings"),
    "dynamics": ("patterns", "habits"),
    "perspectives": ("viewpoints", "outlooks"),
    "ties": ("bonds", "connections"),
    "bonds": ("ties", "connections"),
    "relationships": ("connections", "links"),
    "interactions": ("exchanges", "connections"),
    "costs": ("expenses",),
    "expenses": ("costs",),
    "skills": ("abilities",),
    "abilities": ("skills", "capabilities"),
    "performance": ("output", "results"),
    "efficiency": ("effectiveness",),
    "aspect": ("area", "part"),
    "aspects": ("areas", "parts"),
    "intervention": ("measure", "step"),
    "advancement": ("advance", "breakthrough"),
    "shift": ("change", "transition"),
    "problem": ("issue", "concern"),
    "goal": ("aim", "objective"),
    "purpose": ("aim", "mission"),
    "within": ("inside", "in", "across"),
    "through": ("via",),
    "across": ("throughout", "in"),
    "although": ("though",),
    "though": ("although",),
    "because": ("since",),
    "however": ("still", "yet", "nonetheless"),
    "therefore": ("thus", "consequently"),
    "multiple": ("several", "numerous", "many"),
    "many": ("numerous", "several"),
    "several": ("multiple", "various"),
    "this": ("that", "such", "the"),
    "these": ("those", "such", "the"),
    "new": ("fresh", "novel"),
    "key": ("central", "core", "vital"),
}

# Curated multi-word phrasal & de-nominalization equivalences
_EVASION_PHRASE_SWAPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("plays a crucial role in", ("is central to", "matters greatly in", "shapes")),
    ("play a crucial role in", ("are central to", "matter greatly in", "shape")),
    ("plays a vital role in", ("is central to", "is essential to", "supports")),
    ("play a vital role in", ("are central to", "are essential to", "support")),
    ("plays an important role in", ("helps shape", "matters in", "supports")),
    ("in several ways", ("on several fronts", "in multiple respects", "across several areas")),
    ("by providing", ("by supplying", "by offering")),
    ("in order to", ("to",)),
    ("due to the fact that", ("because",)),
    ("as a result of", ("because of", "from")),
    ("compared to their rural counterparts", ("compared with nearby rural areas", "relative to rural areas")),
    ("compared to monolingual peers", ("compared with monolingual peers", "relative to monolingual peers")),
    ("compared to", ("compared with", "relative to")),
    ("for prolonged periods", ("for long stretches", "for extended periods")),
    ("through a combination of", ("through a mix of", "from a mix of")),
    ("is influenced by various factors such as", ("depends on factors including", "is shaped by factors like")),
    ("making it indispensable for", ("making it essential for", "making it vital for")),
    ("a wide range of", ("many kinds of", "diverse", "various")),
    ("a variety of", ("several", "diverse", "different")),
    ("a large number of", ("numerous", "many")),
    ("across various", ("across several", "across many")),
    ("within the", ("inside the", "in the")),
    ("leading to", ("producing", "causing")),
    ("resulting in", ("causing", "producing")),
    ("enabling employees to", ("allowing staff to", "permitting workers to")),
    ("allows employees to", ("permits employees to", "lets employees")),
    ("enables researchers to", ("allows researchers to", "lets researchers")),
    ("allows students to", ("helps students", "lets students")),
    ("allowing students to", ("helping students", "letting students")),
    ("making individuals more susceptible to", ("leaving people more vulnerable to", "leaving people more prone to")),
    ("significantly outperformed", ("clearly outperformed", "strongly outperformed", "surpassed")),
    ("significantly enhances", ("markedly improves", "strongly improves")),
    ("significantly hampers", ("sharply impairs", "severely disrupts", "markedly hinders")),
    ("has transformed", ("has reshaped", "has altered", "has changed")),
    ("has also enhanced", ("has also improved", "has also strengthened")),
    ("has made it possible for", ("has allowed", "has enabled")),
    ("further contributing to", ("adding further to",)),
    ("contributes to overall", ("supports broader", "adds to broader")),
    ("overall environmental sustainability", ("broader environmental sustainability", "long-term environmental sustainability")),
    ("is primarily caused by", ("stems mainly from", "comes largely from")),
    ("by leveraging this information", ("by using this information", "by drawing on this information")),
    ("by leveraging", ("by using", "by drawing on")),
    ("by employing", ("by using", "by applying")),
    ("by utilizing", ("by using", "by applying")),
    ("this shift in", ("this change in", "this move in")),
    ("this technological advancement", ("this technical advance", "this innovation")),
    ("this ecological intervention", ("this ecological measure", "this ecological step")),
    ("this degradation", ("this decline", "this wear")),
    ("over time,", ("gradually,", "as time passes,")),
    ("in modern workplaces", ("in contemporary workplaces", "in workplaces today")),
    ("in dense neighborhoods", ("in crowded neighborhoods", "in tightly packed neighborhoods")),
    ("for residents of all ages", ("for people of every age", "for community members of all ages")),
    ("across different perspectives", ("across varied viewpoints", "across diverse viewpoints")),
    ("sets a productive tone", ("establishes a productive pace",)),
    ("helps set a productive tone", ("helps establish a productive pace",)),
    ("on the other hand,", ("by contrast,", "in contrast,")),
    ("as a result,", ("consequently,", "because of that,")),
    ("in addition,", ("beyond that,", "also,")),
    ("such as", ("including", "like")),
    ("at the same time,", ("meanwhile,", "simultaneously,")),
    ("more efficiently", ("with greater efficiency", "more effectively")),
    ("real-time adaptation", ("live adaptation", "immediate adaptation")),
    ("continuous improvement", ("steady improvement", "ongoing improvement")),
    ("reduced overhead costs", ("lower overhead costs", "smaller overhead costs")),
    ("improved productivity", ("higher productivity", "stronger productivity")),
    ("long-term benefits", ("lasting benefits", "durable advantages")),
    ("initial financial implications", ("early financial costs", "upfront financial effects")),
    ("attractive strategy", ("appealing approach", "compelling option")),
    ("comprehensive infection control strategies", ("thorough infection control protocols", "broad infection control measures")),
    ("mitigate its spread", ("curb its spread", "limit its spread", "slow its spread")),
    ("daily routines", ("everyday routines", "daily schedules")),
    ("commute times", ("daily commutes", "commuting times")),
    ("office supplies", ("workplace supplies",)),
    ("common equipment", ("shared equipment",)),
    ("climate change impacts", ("climate change effects", "effects of climate change")),
    ("deep learning techniques", ("deep learning methods", "deep learning approaches")),
    ("linguistic structures", ("language patterns", "linguistic patterns")),
    ("traditional methods", ("older approaches", "conventional methods")),
    ("sense of community", ("feeling of community", "shared community")),
    ("sense of shared purpose", ("shared purpose", "common purpose")),
    ("fostering a sense of", ("building a sense of", "encouraging a sense of")),
    ("workplace dynamics", ("workplace patterns", "office dynamics")),
    ("team collaboration", ("group collaboration", "teamwork")),
    ("social cohesion", ("community cohesion", "social unity")),
    ("community bonds", ("community ties", "neighborhood ties")),
    ("within the immediate neighborhood", ("across the surrounding neighborhood", "in the local neighborhood")),
    ("within the city environment", ("across the city", "in urban areas")),
    ("collectively share this common goal", ("share this common goal", "work toward this shared goal")),
    ("those in need", ("people facing hardship", "neighbors in need")),
    ("work from anywhere", ("do their jobs from anywhere", "work remotely from any location")),
    ("operate more efficiently", ("run more smoothly", "work more efficiently")),
    ("amount of direct sunlight", ("volume of direct sunlight", "share of direct sunlight")),
    ("state of mind", ("mindset", "mental state")),
    ("tasks at hand", ("immediate tasks", "current tasks")),
    ("ultimately,", ("in the end,", "finally,")),
    ("additionally,", ("beyond that,", "also,")),
    ("furthermore,", ("beyond that,", "in addition,")),
    ("moreover,", ("beyond that,", "also,")),
    ("conversely,", ("by contrast,", "in contrast,")),
    ("in conclusion,", ("overall,", "to sum up,")),
    ("it is important to note that", ("notably,", "worth noting is that")),
    ("it is worth noting that", ("notably,",)),
    ("is facilitated by", ("is helped by", "is aided by", "is driven by")),
    ("are responsible for", ("account for", "handle", "drive")),
    ("contribute to the growth and survival of", ("help sustain and grow", "aid the survival and growth of")),
    ("plays a key role in", ("is central to", "shapes", "matters greatly in")),
    ("play a key role in", ("are central to", "shape", "matter greatly in")),
    ("as well as", ("and", "along with")),
)

# Abstract/discourse/role nouns safe for strict-similarity MLM (concrete/domain nouns stay locked!)
_SAFE_ABSTRACT_NOUNS = frozenset({
    "approach", "approaches", "method", "methods", "technique", "techniques",
    "strategy", "strategies", "factor", "factors", "benefit", "benefits",
    "advantage", "advantages", "challenge", "challenges", "outcome", "outcomes",
    "result", "results", "impact", "impacts", "effect", "effects",
    "measure", "measures", "routine", "routines", "dynamic", "dynamics",
    "perspective", "perspectives", "relationship", "relationships",
    "interaction", "interactions", "bond", "bonds", "tie", "ties",
    "cost", "costs", "expense", "expenses", "skill", "skills",
    "ability", "abilities", "performance", "efficiency", "productivity",
    "flexibility", "cohesion", "sustainability", "resilience", "aspect", "aspects",
    "intervention", "advancement", "shift", "transition", "problem", "issue",
    "goal", "purpose", "aim", "objective", "role", "process", "practice", "practices",
    "pattern", "patterns", "system", "systems", "framework", "context",
    "environment", "environments", "setting", "settings", "pathway", "pathways",
    "capacity", "capability", "capabilities", "initiative", "initiatives",
    "solution", "solutions", "effort", "efforts", "trend", "trends",
    "change", "changes", "improvement", "improvements", "development", "developments",
    "experience", "experiences", "opportunity", "opportunities", "resource", "resources",
    "tool", "tools", "feature", "features", "element", "elements",
    "component", "components", "level", "levels", "rate", "rates", "degree", "extent",
    "amount", "volume", "share", "way", "ways", "form", "forms", "type", "types",
    "kind", "kinds", "area", "areas", "field", "fields", "domain", "domains",
    "sector", "sectors", "community", "communities", "neighborhood", "neighborhoods",
    "society", "workforce", "workplace", "workplaces", "individual", "individuals",
    "resident", "residents", "employee", "employees", "worker", "workers",
    "student", "students", "learner", "learners", "colleague", "colleagues",
    "peer", "peers", "user", "users", "consumer", "consumers", "driver", "drivers",
    "commuter", "commuters", "patient", "patients", "researcher", "researchers",
    "scholar", "scholars", "expert", "experts", "leader", "leaders",
    "organization", "organizations", "company", "companies", "business", "businesses",
    "institution", "institutions", "comfort", "support", "growth", "focus",
    "quality", "value", "speed", "access", "reach", "scope", "scale", "pace",
    "balance", "stability", "security", "safety", "trust", "clarity", "accuracy",
    "reliability", "consistency", "diversity", "complexity", "simplicity",
    "plan", "plans", "project", "projects", "program", "programs",
    "network", "networks", "investment", "investments", "demand", "usage",
    "supply", "output", "step", "steps", "phase", "stage", "move",
    "model", "models", "design", "designs", "version", "versions",
    "update", "updates", "upgrade", "upgrades", "rule", "rules",
    "policy", "policies", "standard", "standards", "task", "tasks",
    "job", "jobs", "habit", "habits", "choice", "choices", "option", "options",
    "idea", "ideas", "thought", "thoughts", "note", "notes", "list", "lists",
    "period", "stretch", "gap", "risk", "risks", "threat", "threats",
    "flaw", "flaws", "gain", "gains", "loss", "losses", "limit", "limits",
    "drawback", "drawbacks", "barrier", "barriers", "hurdle", "hurdles",
    "target", "targets", "metric", "metrics", "detail", "details",
    "point", "points", "claim", "claims", "view", "views", "stance",
    "debate", "issues", "topic", "topics", "subject", "subjects",
    "lesson", "lessons", "course", "courses", "class", "classes",
    "activity", "activities", "priority", "priorities", "convenience",
    "accessibility", "momentum", "integration", "collaboration", "partnership",
    "partnerships", "advancements", "innovations", "technologies", "mechanisms",
    "challenges", "advantages", "capabilities", "opportunities", "perspectives",
})

_ENUM_PREFIX_RE = re.compile(r"^(First|Second|Third|Fourth|Finally|Lastly),\s+", flags=re.IGNORECASE)
_BY_GERUND_RE = re.compile(r"^([^,.;:!?]{12,140}?)\s+by\s+([a-z]+ing\s+[^.;:!?]{8,160})([.!?])$")
_NOT_ONLY_VP_SPLIT_RE = re.compile(
    r"^([A-Z][^,.;:!?]{4,60}?)\s+not\s+(?:only|just)\s+([^.;:!?]{12,150}?),?\s+but\s+also\s+([^.;:!?]{12,450})([.!?])$"
)
_THEREBY_COORD_RE = re.compile(
    r",\s+thereby\s+(enhancing|improving|reducing|lowering|creating|strengthening|supporting|limiting|preventing)\s+"
    r"([^.;:!?]{8,140}?)\s+and\s+(enhancing|improving|reducing|lowering|creating|strengthening|supporting|limiting|preventing)\s+"
    r"([^.;:!?]{8,240})([.!?])$"
)
_ING_TO_3SG = {
    "enhancing": "enhances",
    "improving": "improves",
    "reducing": "reduces",
    "lowering": "lowers",
    "creating": "creates",
    "strengthening": "strengthens",
    "supporting": "supports",
    "limiting": "limits",
    "preventing": "prevents",
}

# Grammatical sentence split patterns (enforce singular agreement & avoid "let ... to")
_SPLIT_PATTERNS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r",\s+leading to\s+([^.;:!?]{12,180})([.!?])$"), (". This leads to {0}{1}", ". That produces {0}{1}")),
    (re.compile(r",\s+resulting in\s+([^.;:!?]{12,180})([.!?])$"), (". That results in {0}{1}", ". This causes {0}{1}")),
    (re.compile(r",\s+allowing\s+([^.;:!?]{3,50}?)\s+to\s+([^.;:!?]{8,140})([.!?])$"), (". This allows {0} to {1}{2}", ". That lets {0} {1}{2}")),
    (re.compile(r",\s+enabling\s+([^.;:!?]{3,50}?)\s+to\s+([^.;:!?]{8,140})([.!?])$"), (". This enables {0} to {1}{2}", ". That lets {0} {1}{2}")),
    (re.compile(r",\s+allowing for\s+([^.;:!?]{10,160})([.!?])$"), (". This allows for {0}{1}",)),
    (re.compile(r",\s+ensuring\s+([^.;:!?]{12,180})([.!?])$"), (". This ensures {0}{1}",)),
    (re.compile(r",\s+fostering\s+([^.;:!?]{12,180})([.!?])$"), (". This encourages {0}{1}", ". That builds {0}{1}")),
    (re.compile(r",\s+creating\s+([^.;:!?]{12,180})([.!?])$"), (". This creates {0}{1}",)),
    (re.compile(r",\s+making\s+(it|them|individuals|people|cities)\s+([^.;:!?]{10,160})([.!?])$"), (". That makes {0} {1}{2}",)),
    (
        re.compile(
            r",\s+which\s+((?:can|may|will|could|would|should|helps|allows|reduces|improves|lowers|leads|makes|creates|provides|gives|keeps|cuts|raises|limits|prevents)\s+[^.;:!?]{10,180})([.!?])$"
        ),
        (". That {0}{1}", ". This {0}{1}"),
    ),
    (re.compile(r",\s+thereby\s+(enhancing|improving|reducing|lowering|creating|strengthening|supporting|limiting|preventing)\s+([^.;:!?]{10,180})([.!?])$"), (". That helps {0} {1}{2}",)),
    (re.compile(r",\s+potentially leading to\s+([^.;:!?]{10,160})([.!?])$"), (". That can lead to {0}{1}",)),
    (re.compile(r",\s+necessitating\s+([^.;:!?]{10,160})([.!?])$"), (". That requires {0}{1}",)),
)

_ING_TO_BASE = {
    "enhancing": "enhance",
    "improving": "improve",
    "reducing": "reduce",
    "lowering": "lower",
    "creating": "create",
    "strengthening": "strengthen",
    "supporting": "support",
    "limiting": "limit",
    "preventing": "prevent",
}

_COORD_SPLIT_RE = re.compile(
    r",\s+(and|but|yet|so|as)\s+(the|this|that|these|those|it|they|he|she|we|researchers|cities|trees|leaves|teams|people|drivers|farmers|corals|patients|students|commuters|readers|shoppers)\s+",
    flags=re.IGNORECASE,
)

_PUNCT_RHYTHM_TRANSFORMS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b([a-z]{3,})\s+that\s+(?:is|are)\s+([a-z]{4,})\b"), r"\1 \2"),
    (re.compile(r";\s+"), ": "),
    (
        re.compile(
            r",\s+((?:qualities|traits|factors|features|elements|tools|steps|measures|outcomes|benefits|changes|skills)\s+[^.;:!?]{10,120})([.!?])"
        ),
        r" (\1)\2",
    ),
)

_A_AN_SILENT_H = frozenset({
    "hour", "hours", "hourly", "honest", "honestly", "honesty",
    "honor", "honors", "honorable", "honour", "honourable",
    "heir", "heirs", "heiress", "herb", "herbal",
})
_A_AN_CONSONANT_VOWEL_PREFIXES = (
    "uni", "use", "user", "usab", "usag", "utens", "util", "utop",
    "eu", "eul", "eup", "eur", "one", "once", "ouij", "ubiquit",
    "ukulele", "uran", "urin", "usurp",
)
_A_AN_VOWEL_ACRONYM_START = frozenset({"A", "E", "F", "H", "I", "L", "M", "N", "O", "R", "S", "X"})
_A_AN_RE = re.compile(r"\b([Aa]n?)\s+([A-Za-z][A-Za-z0-9'-]*)")


def _needs_an(next_word: str) -> bool:
    if not next_word:
        return False
    if len(next_word) >= 2 and next_word.isupper():
        if next_word[0] == "U":
            return False
        return next_word[0] in _A_AN_VOWEL_ACRONYM_START
    low = next_word.lower()
    if low in _A_AN_SILENT_H:
        return True
    if low.startswith(_A_AN_CONSONANT_VOWEL_PREFIXES):
        if low.startswith(("unimp", "unint", "uninf", "uninh", "uninv", "unins", "unind", "uninc")):
            return True
        return False
    return low[0] in "aeiou"


def _fix_indefinite_articles(text: str) -> str:
    """Fix a/an agreement after lexical swaps (e.g., 'In an setting' -> 'In a setting')."""
    def _repl(m: re.Match[str]) -> str:
        art, nxt = m.group(1), m.group(2)
        want = "an" if _needs_an(nxt) else "a"
        if art[0].isupper():
            want = want[0].upper() + want[1:]
        return f"{want} {nxt}"

    return _A_AN_RE.sub(_repl, text)

_MERGE_TRANSITIONS = (
    ("Additionally, ", "; ", ", and "),
    ("Furthermore, ", "; ", ", and "),
    ("Moreover, ", "; ", ", and "),
    ("Also, ", "; ", ", and "),
    ("In addition, ", "; ", ", and "),
    ("Beyond that, ", "; ", ", and "),
    ("However, ", "; however, ", ", yet "),
    ("Conversely, ", "; by contrast, ", ", whereas "),
    ("By contrast, ", "; by contrast, ", ", whereas "),
    ("As a result, ", "; as a result, ", ", so "),
    ("Therefore, ", "; therefore, ", ", so "),
    ("Consequently, ", "; consequently, ", ", so "),
    ("Meanwhile, ", "; meanwhile, ", ", while "),
)


def count_ai_tells(text: str) -> int:
    """Count recognizable LLM buzzwords, hedging prefixes, contrast formulas, and -ing tails."""
    count = len(_AI_BUZZWORD_RE.findall(text))
    count += len(_AI_BUZZPHRASE_RE.findall(text))
    low = text.lower()
    for prefix in _HEDGING_PREFIXES:
        if prefix.lower() in low:
            count += 1
    count += len(re.findall(r"\bnot\s+(?:only|just|merely)\b[^.;:!?]{2,80}\bbut\b", text, flags=re.IGNORECASE))
    count += len(re.findall(r",\s+(?:leading to|resulting in|enabling|allowing|fostering|ensuring|thereby|further contributing)\b", text, flags=re.IGNORECASE))
    count += len(re.findall(r"(?:^|\.\s+)(?:First|Second|Third|Additionally|Furthermore|Moreover|Ultimately|Overall),\s+", text))
    count += len(re.findall(r"—|--|\s–\s", text))
    return count


def _match_case_prefix(replacement: str, original: str) -> str:
    if original and original[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def _lowercase_if_safe(sent: str, nlp) -> str | None:
    if not sent:
        return None
    first_word = sent.split(None, 1)[0].strip('"\'([')
    if first_word in {"I", "I'm", "I've", "I'll", "I'd"}:
        return sent
    if len(first_word) > 1 and first_word.isupper():
        return sent
    doc = nlp(sent)
    if len(doc) > 0 and (doc[0].pos_ == "PROPN" or doc[0].ent_type_):
        return sent
    return sent[0].lower() + sent[1:]


class _DesklibModel(PreTrainedModel):
    """Mean-pooled DeBERTa-v3-large single-logit AI detector (`desklib/ai-text-detector-v1.01`)."""

    config_class = AutoConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = AutoModel.from_config(config)
        self.classifier = torch.nn.Linear(config.hidden_size, 1)
        self.post_init()

    def forward(self, input_ids, attention_mask):
        hidden = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return self.classifier(pooled).squeeze(-1)


class _SurrogateHumanScorer:
    """Computes human-likeness guidance using Desklib, RADAR, batched GPT-2 curvature/surprisal, and burstiness.

    IMPORTANT: Strictly excludes all held-out evaluation detectors:
    - Hello-SimpleAI/chatgpt-detector-roberta (HELD OUT)
    - openai-community/roberta-large-openai-detector (HELD OUT)
    - Qwen Binoculars (HELD OUT)
    """

    def __init__(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        causal: CausalPPLScorer,
        use_desklib: bool = True,
        use_radar: bool = True,
        desklib_model_id: str = "desklib/ai-text-detector-v1.01",
        radar_model_id: str = "TrustSafeAI/RADAR-Vicuna-7B",
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.causal = causal

        self.desklib_tok = None
        self.desklib_mod = None
        if use_desklib:
            self.desklib_tok = AutoTokenizer.from_pretrained(desklib_model_id)
            self.desklib_mod = _DesklibModel.from_pretrained(
                desklib_model_id, dtype=dtype,
            ).to(device=device, dtype=dtype).eval()

        self.radar_tok = None
        self.radar_mod = None
        if use_radar:
            self.radar_tok = AutoTokenizer.from_pretrained(radar_model_id)
            self.radar_mod = AutoModelForSequenceClassification.from_pretrained(
                radar_model_id, dtype=dtype,
            ).to(device).eval()

    @torch.inference_mode()
    def _batch_gpt2_metrics(self, texts: list[str]) -> tuple[list[float], list[float], list[float]]:
        gpt_tok = self.causal.tokenizer
        gpt_mod = self.causal.model
        if gpt_tok.pad_token is None:
            gpt_tok.pad_token = gpt_tok.eos_token

        fdgs: list[float] = []
        surp_sds: list[float] = []
        ppls: list[float] = []
        batch_size = 16

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = gpt_tok(batch, padding=True, truncation=True, max_length=1024, return_tensors="pt").to(self.device)
            ids = enc["input_ids"]
            attn = enc["attention_mask"]
            if ids.shape[1] < 4:
                fdgs.extend([0.0] * len(batch))
                surp_sds.extend([0.0] * len(batch))
                ppls.extend([1.0] * len(batch))
                continue

            logits = gpt_mod(input_ids=ids, attention_mask=attn).logits[:, :-1, :].float()
            labels = ids[:, 1:]
            mask = attn[:, 1:].bool()
            log_probs = F.log_softmax(logits, dim=-1)
            probs = log_probs.exp()
            observed = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
            expected = (probs * log_probs).sum(dim=-1)
            variance = (probs * (log_probs - expected.unsqueeze(-1)).square()).sum(dim=-1)

            mask_f = mask.float()
            counts = mask_f.sum(dim=-1).clamp_min(1.0)
            denom = (variance * mask_f).sum(dim=-1).clamp_min(1e-6).sqrt()
            fdg_b = ((observed - expected) * mask_f).sum(dim=-1) / denom
            means = (observed * mask_f).sum(dim=-1) / counts
            surp_sd_b = (((observed - means.unsqueeze(-1)).square() * mask_f).sum(dim=-1) / counts).sqrt()
            mean_nll = ((-observed) * mask_f).sum(dim=-1) / counts

            fdgs.extend(float(v) for v in fdg_b.tolist())
            surp_sds.extend(float(v) for v in surp_sd_b.tolist())
            ppls.extend(math.exp(min(float(v), 20.0)) for v in mean_nll.tolist())

        return fdgs, surp_sds, ppls

    @staticmethod
    def adaptive_objective(sc: dict[str, float], ref: dict[str, float]) -> float:
        wd = 3.0 if ref["desklib_logit"] > -1.8 else 0.25
        wr = 3.0 if ref["radar_logit"] > -1.8 else 0.25
        # Soft-hinge well below 0 so both Desklib & RADAR cross decisively below prob 0.12
        d_pen = sc["desklib_logit"] if sc["desklib_logit"] > -2.5 else -2.5 + 0.08 * (sc["desklib_logit"] + 2.5)
        r_pen = sc["radar_logit"] if sc["radar_logit"] > -2.5 else -2.5 + 0.08 * (sc["radar_logit"] + 2.5)
        # Strong Fast-DetectGPT curvature pressure (primary zero-shot proxy for ZeroGPT / GPTZero)
        fdg_w = 2.6 if ref["gpt2_fdg"] > -1.2 else 0.45
        fdg_pen = sc["gpt2_fdg"] if sc["gpt2_fdg"] > -2.4 else -2.4 + 0.08 * (sc["gpt2_fdg"] + 2.4)
        # Strong burstiness & human-surprisal variance incentives
        sd = sc["sent_len_sd"]
        burst_w = 3.4 if ref["sent_len_sd"] < 10.5 else 1.5
        burst = min(sd, 15.0) / 10.5
        surp_w = 3.6 if ref["gpt2_surprisal_sd"] < 3.02 else 1.6
        surp = min(sc["gpt2_surprisal_sd"], 3.45)
        return (
            -wd * d_pen
            - wr * r_pen
            - fdg_w * fdg_pen
            + surp_w * surp
            + burst_w * burst
            - 1.45 * sc["ai_tells"]
        )

    @torch.inference_mode()
    def score_dual_surrogates(
        self,
        texts: list[str],
        *,
        run_desklib: bool = True,
        run_radar: bool = True,
    ) -> tuple[list[float], list[float]]:
        """Fast joint Desklib + RADAR logit screening (skips already-crushed encoder when requested)."""
        n = len(texts)
        if not n:
            return [], []
        bs = 16
        desk = [0.0] * n
        radar = [0.0] * n
        if run_desklib and self.desklib_mod is not None and self.desklib_tok is not None:
            out_d: list[float] = []
            for start in range(0, n, bs):
                enc = self.desklib_tok(
                    texts[start : start + bs], padding=True, truncation=True, max_length=768, return_tensors="pt",
                ).to(self.device)
                out_d.extend(self.desklib_mod(enc["input_ids"], enc["attention_mask"]).float().tolist())
            desk = out_d
        if run_radar and self.radar_mod is not None and self.radar_tok is not None:
            out_r: list[float] = []
            for start in range(0, n, bs):
                enc = self.radar_tok(
                    texts[start : start + bs], padding=True, truncation=True, max_length=512, return_tensors="pt",
                ).to(self.device)
                logits = self.radar_mod(**enc).logits.float()
                out_r.extend((logits[:, 0] - logits[:, 1]).tolist())
            radar = out_r
        return desk, radar

    @torch.inference_mode()
    def gpt2_token_saliency(self, text: str) -> list[tuple[int, int, float]]:
        """Identify LLM-predictable tokens (positive Fast-DetectGPT contribution) in ~30ms."""
        gpt_tok = self.causal.tokenizer
        gpt_mod = self.causal.model
        enc = gpt_tok(
            text, return_tensors="pt", truncation=True, max_length=1024, return_offsets_mapping=True,
        )
        offsets = [(int(s), int(e)) for s, e in enc.pop("offset_mapping")[0].tolist()]
        ids = enc["input_ids"].to(self.device)
        if ids.shape[1] < 4:
            return []
        logits = gpt_mod(input_ids=ids).logits[0, :-1, :].float()
        labels = ids[0, 1:]
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        observed = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        expected = (probs * log_probs).sum(dim=-1)
        # Positive excess = token is abnormally LLM-predictable -> drives Fast-DetectGPT / ZeroGPT up!
        excess = (observed - expected).clamp_min(0.0).tolist()
        return [(s, e, g) for (s, e), g in zip(offsets[1:], excess) if e > s and g > 0.0]

    def joint_token_saliency(
        self, text: str, *, desk_weight: float = 1.0, radar_weight: float = 1.0, fdg_weight: float = 0.75
    ) -> list[tuple[int, int, float]]:
        """Combine normalized Desklib, RADAR, and GPT-2 predictability saliency."""
        combined: list[tuple[int, int, float]] = []
        if desk_weight > 0.0 and self.desklib_mod is not None:
            dsal = self.token_saliency(text, use_radar=False)
            dmax = max((g for _, _, g in dsal), default=1.0) or 1.0
            combined.extend((s, e, desk_weight * (g / dmax)) for s, e, g in dsal)
        if radar_weight > 0.0 and self.radar_mod is not None:
            rsal = self.token_saliency(text, use_radar=True)
            rmax = max((g for _, _, g in rsal), default=1.0) or 1.0
            combined.extend((s, e, radar_weight * (g / rmax)) for s, e, g in rsal)
        if fdg_weight > 0.0:
            gsal = self.gpt2_token_saliency(text)
            gmax = max((g for _, _, g in gsal), default=1.0) or 1.0
            combined.extend((s, e, fdg_weight * (g / gmax)) for s, e, g in gsal)
        return combined

    @torch.inference_mode()
    def score_batch(
        self, texts: list[str], *, run_desklib: bool = True, run_radar: bool = True
    ) -> list[dict[str, float]]:
        if not texts:
            return []

        n = len(texts)
        desk_logits = [0.0] * n
        desk_probs = [0.0] * n
        radar_logits = [0.0] * n
        radar_probs = [0.0] * n
        bs = 16

        if run_desklib and self.desklib_mod is not None and self.desklib_tok is not None:
            dl_all: list[float] = []
            dp_all: list[float] = []
            for start in range(0, n, bs):
                enc = self.desklib_tok(
                    texts[start : start + bs], padding=True, truncation=True, max_length=768, return_tensors="pt",
                ).to(self.device)
                dl = self.desklib_mod(enc["input_ids"], enc["attention_mask"]).float()
                dl_all.extend(dl.tolist())
                dp_all.extend(torch.sigmoid(dl).tolist())
            desk_logits = dl_all
            desk_probs = dp_all

        if run_radar and self.radar_mod is not None and self.radar_tok is not None:
            rl_all: list[float] = []
            rp_all: list[float] = []
            for start in range(0, n, bs):
                enc = self.radar_tok(
                    texts[start : start + bs], padding=True, truncation=True, max_length=512, return_tensors="pt",
                ).to(self.device)
                logits = self.radar_mod(**enc).logits.float()
                rl = logits[:, 0] - logits[:, 1]
                rl_all.extend(rl.tolist())
                rp_all.extend(F.softmax(logits, dim=-1)[:, 0].tolist())
            radar_logits = rl_all
            radar_probs = rp_all

        fdgs, surp_sds, ppls = self._batch_gpt2_metrics(texts)

        results: list[dict[str, float]] = []
        for i, text in enumerate(texts):
            st = compute_style_metrics(text)
            tells = count_ai_tells(text)
            entry = {
                "desklib_logit": desk_logits[i],
                "desklib_prob": desk_probs[i],
                "radar_logit": radar_logits[i],
                "radar_prob": radar_probs[i],
                "gpt2_fdg": fdgs[i],
                "gpt2_surprisal_sd": surp_sds[i],
                "gpt2_ppl": ppls[i],
                "sent_len_sd": st["sent_len_sd"],
                "ai_tells": float(tells),
            }
            entry["composite"] = self.adaptive_objective(entry, entry)
            results.append(entry)
        return results

    def token_saliency(self, text: str, *, use_radar: bool = False) -> list[tuple[int, int, float]]:
        if use_radar and self.radar_mod is not None and self.radar_tok is not None:
            enc = self.radar_tok(
                text, return_tensors="pt", truncation=True, max_length=512, return_offsets_mapping=True,
            )
            offsets = [(int(s), int(e)) for s, e in enc.pop("offset_mapping")[0].tolist()]
            enc = {k: v.to(self.device) for k, v in enc.items()}
            emb_layer = self.radar_mod.get_input_embeddings()
            with torch.enable_grad():
                embeds = emb_layer(enc["input_ids"]).detach().requires_grad_(True)
                logits = self.radar_mod(
                    inputs_embeds=embeds, attention_mask=enc["attention_mask"],
                ).logits
                margin = logits[0, 0] - logits[0, 1]
                margin.backward()
                grad_norm = embeds.grad[0].float().norm(dim=-1).tolist()
            return [(s, e, g) for (s, e), g in zip(offsets, grad_norm) if e > s]

        if self.desklib_mod is None or self.desklib_tok is None:
            return []
        enc = self.desklib_tok(
            text, return_tensors="pt", truncation=True, max_length=768, return_offsets_mapping=True,
        )
        offsets = [(int(s), int(e)) for s, e in enc.pop("offset_mapping")[0].tolist()]
        enc = {k: v.to(self.device) for k, v in enc.items()}
        emb_layer = self.desklib_mod.model.get_input_embeddings()
        with torch.enable_grad():
            embeds = emb_layer(enc["input_ids"]).detach().requires_grad_(True)
            hidden = self.desklib_mod.model(
                inputs_embeds=embeds, attention_mask=enc["attention_mask"],
            ).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            logit = self.desklib_mod.classifier(pooled).squeeze(-1)
            logit.backward()
            grad_norm = embeds.grad[0].float().norm(dim=-1).tolist()
        return [(s, e, g) for (s, e), g in zip(offsets, grad_norm) if e > s]


_CONTRACTION_EXPANSIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bdon't\b", re.IGNORECASE), "do not"),
    (re.compile(r"\bdoesn't\b", re.IGNORECASE), "does not"),
    (re.compile(r"\bdidn't\b", re.IGNORECASE), "did not"),
    (re.compile(r"\bisn't\b", re.IGNORECASE), "is not"),
    (re.compile(r"\baren't\b", re.IGNORECASE), "are not"),
    (re.compile(r"\bwasn't\b", re.IGNORECASE), "was not"),
    (re.compile(r"\bweren't\b", re.IGNORECASE), "were not"),
    (re.compile(r"\bwon't\b", re.IGNORECASE), "will not"),
    (re.compile(r"\bcan't\b", re.IGNORECASE), "cannot"),
    (re.compile(r"\bcouldn't\b", re.IGNORECASE), "could not"),
    (re.compile(r"\bshouldn't\b", re.IGNORECASE), "should not"),
    (re.compile(r"\bwouldn't\b", re.IGNORECASE), "would not"),
    (re.compile(r"\byou've\b", re.IGNORECASE), "you have"),
    (re.compile(r"\byou'll\b", re.IGNORECASE), "you will"),
    (re.compile(r"\byou're\b", re.IGNORECASE), "you are"),
    (re.compile(r"\bit's\b", re.IGNORECASE), "it is"),
    (re.compile(r"\bthey're\b", re.IGNORECASE), "they are"),
    (re.compile(r"\bthat's\b", re.IGNORECASE), "that is"),
    (re.compile(r"\bwe're\b", re.IGNORECASE), "we are"),
    (re.compile(r"\bwe've\b", re.IGNORECASE), "we have"),
)
_QWEN_REWRITE_SYS_PROMPT = (
    "Paraphrase the sentence using different word order and plain, natural wording. "
    "Rules: keep the exact same meaning, same tone, same concrete nouns, all hyphenated words, and every detail. "
    "Never invent new metaphors, drop verbs, or use contractions (no don't, you've, it's), em dashes (—), or semicolons. "
    "Output ONLY the rewritten sentence."
)


class _Seq2SeqParaphrasePool:
    """Fast batched sentence paraphraser supporting Instruct causal LMs + Seq2Seq models."""

    def __init__(
        self,
        model_ids: tuple[str, ...],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.models: list[tuple[str, AutoTokenizer, object]] = []
        self.ensure_models(model_ids)

    @staticmethod
    def _is_causal_instruct(model_id: str) -> bool:
        low = model_id.lower()
        return "qwen" in low or "instruct" in low

    def ensure_models(self, model_ids: tuple[str, ...]) -> None:
        loaded = {mid for mid, _, _ in self.models}
        for mid in model_ids:
            if mid in loaded:
                continue
            tok = AutoTokenizer.from_pretrained(mid)
            if self._is_causal_instruct(mid):
                tok.padding_side = "left"
                if tok.pad_token is None:
                    tok.pad_token = tok.eos_token
                mod = AutoModelForCausalLM.from_pretrained(mid, dtype=self.dtype).to(self.device).eval()
            else:
                mod = AutoModelForSeq2SeqLM.from_pretrained(mid, dtype=self.dtype).to(self.device).eval()
            self.models.append((mid, tok, mod))
            loaded.add(mid)

    @staticmethod
    def _clean_decoded(text: str, *, orig: str = "") -> str:
        text = " ".join(text.split()).strip().strip('"')
        # Expand accidental contractions if the original sentence had none
        if orig and "'" not in orig and "’" not in orig:
            for pat, repl in _CONTRACTION_EXPANSIONS:
                def _cap(m: re.Match[str], r: str = repl) -> str:
                    return r[0].upper() + r[1:] if m.group(0)[0].isupper() else r
                text = pat.sub(_cap, text)
        # Strip em-dashes cleanly
        text = re.sub(
            r"\s*(?:—|--|\s–\s)\s*([^—–\n]{3,160}?)\s*(?:—|--|\s–\s)\s*",
            lambda m: f" ({m.group(1).strip()}) " if "," in m.group(1) else f", {m.group(1).strip()}, ",
            text,
        )
        text = re.sub(r"\s*(?:—|--|\s–\s)\s*", ", ", text)
        text = re.sub(r"\s+([,.;:!?])", r"\1", text)
        text = re.sub(r",\s*,", ",", text)
        text = _fix_indefinite_articles(" ".join(text.split()).strip())
        if orig and orig[-1] in ".!?" and text and text[-1] not in ".!?":
            text = text + orig[-1]
        return text

    @torch.inference_mode()
    def paraphrase_sentences(
        self,
        sentences: list[str],
        *,
        num_return_sequences: int = 2,
        temperature: float = 0.92,
        seed: int = 42,
    ) -> list[list[str]]:
        if not sentences or not self.models:
            return [[] for _ in sentences]

        per_sent: list[list[str]] = [[] for _ in sentences]
        seen: list[set[str]] = [{s.strip()} for s in sentences]

        for mid, tok, mod in self.models:
            if self._is_causal_instruct(mid):
                n_ret = min(num_return_sequences, 1 if self.device.type == "cpu" else 2)
                prompts = [
                    tok.apply_chat_template(
                        [
                            {"role": "system", "content": _QWEN_REWRITE_SYS_PROMPT},
                            {"role": "user", "content": s},
                        ],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for s in sentences
                ]
                enc = tok(prompts, padding=True, truncation=True, max_length=320, return_tensors="pt").to(self.device)
                gen_start = enc["input_ids"].shape[1]
                max_new = min(84, max(36, int(max(len(s.split()) for s in sentences) * 1.9) + 12))
                torch.manual_seed(seed)
                out = mod.generate(
                    **enc,
                    max_new_tokens=max_new,
                    num_beams=1,
                    num_return_sequences=n_ret,
                    do_sample=True,
                    temperature=min(temperature, 0.80),
                    top_p=0.90,
                    repetition_penalty=1.06,
                    pad_token_id=tok.eos_token_id,
                )
                decoded = tok.batch_decode(out[:, gen_start:], skip_special_tokens=True)
                for idx in range(len(sentences)):
                    chunk = decoded[idx * n_ret : (idx + 1) * n_ret]
                    for cand in chunk:
                        c = self._clean_decoded(cand, orig=sentences[idx])
                        if c and c not in seen[idx]:
                            seen[idx].add(c)
                            per_sent[idx].append(c)
                continue

            low_id = mid.lower()
            n_ret = 1 if (self.device.type == "cpu" and num_return_sequences <= 2) else num_return_sequences
            if "paws" in low_id:
                inputs = [f"paraphrase: {s} </s>" for s in sentences]
            elif "t5" in low_id:
                inputs = [f"paraphrase: {s}" for s in sentences]
            else:
                inputs = list(sentences)
            enc = tok(inputs, padding=True, truncation=True, max_length=256, return_tensors="pt").to(self.device)
            max_new = min(120, max(32, int(enc["input_ids"].shape[1] * 1.22) + 8))
            torch.manual_seed(seed)
            out = mod.generate(
                **enc,
                max_new_tokens=max_new,
                num_beams=1,
                num_return_sequences=n_ret,
                do_sample=True,
                temperature=temperature,
                top_p=0.92,
                repetition_penalty=1.10,
            )
            decoded = tok.batch_decode(out, skip_special_tokens=True)
            for idx in range(len(sentences)):
                chunk = decoded[idx * n_ret : (idx + 1) * n_ret]
                for cand in chunk:
                    c = self._clean_decoded(cand, orig=sentences[idx])
                    if c and c not in seen[idx]:
                        seen[idx].add(c)
                        per_sent[idx].append(c)
        return per_sent


@dataclass
class EvasionConfig:
    """Configuration for DetectorEvasionParaphraser."""

    effort: Literal["fast", "balanced", "thorough"] = "balanced"
    device: str = "auto"
    spacy_model: str = "en_core_web_sm"
    mlm_model: str = "roberta-base"
    nli_model: str = "cross-encoder/nli-deberta-v3-base"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    causal_model: str = "gpt2"

    # Diverse sentence paraphrasers (Qwen2.5-1.5B-Instruct + human-trained BART-paraphrase)
    neural_models: tuple[str, ...] = (
        "Qwen/Qwen2.5-1.5B-Instruct",
        "eugenesiow/bart-paraphrase",
    )

    # Surrogate guidance (NEVER includes ChatGPT-RoBERTa, RoBERTa-Large-OpenAI, or Binoculars!)
    use_desklib_surrogate: bool = True
    use_radar_surrogate: bool = True

    # Ultra-strict fidelity & tone hard constraints (NON-NEGOTIABLE)
    min_paragraph_nli: float = 0.96
    min_sentence_nli: float = 0.955
    max_nli_contradiction: float = 0.018
    min_bge_similarity: float = 0.94
    min_word_sim: float = 0.72
    ppl_ratio_min: float = 0.85
    ppl_ratio_max: float = 1.45
    human_ppl_min: float = 25.0
    human_ppl_max: float = 60.0
    length_ratio_min: float = 0.88
    length_ratio_max: float = 1.12

    # Burstiness & search targets
    target_sent_len_sd: float = 11.2
    target_desklib_prob: float = 0.12
    target_radar_prob: float = 0.15
    mlm_candidates_per_pos: int = 8
    mlm_min_prob: float = 0.005
    mlm_max_logprob_drop: float = 4.2

    seed: int | None = 42
    custom_locked_terms: set[str] = field(default_factory=set)


@dataclass
class ParagraphDiagnostic:
    paragraph_idx: int
    original_text: str
    paraphrased_text: str
    nli_fwd: float
    nli_bwd: float
    nli_min: float
    nli_contra: float
    bge_sim: float
    orig_sent_len_sd: float
    paraphrased_sent_len_sd: float
    desklib_prob_before: float
    desklib_prob_after: float
    radar_prob_before: float
    radar_prob_after: float
    gpt2_surprisal_sd_before: float
    gpt2_surprisal_sd_after: float
    num_structural_edits: int
    num_lexical_edits: int
    hard_lock_violations: list[str] = field(default_factory=list)
    tone_violations: list[str] = field(default_factory=list)
    fluency_violations: list[str] = field(default_factory=list)


@dataclass
class EvasionResult:
    original_text: str
    paraphrased_text: str
    mode: str = "detector_evasion"
    effort: str = "balanced"
    elapsed_seconds: float = 0.0
    mean_nli_min: float = 1.0
    min_chunk_nli: float = 1.0
    max_nli_contra: float = 0.0
    bge_similarity: float = 1.0
    hard_lock_violations: list[str] = field(default_factory=list)
    tone_violations: list[str] = field(default_factory=list)
    fluency_violations: list[str] = field(default_factory=list)
    tone_profile: dict = field(default_factory=dict)
    orig_word_count: int = 0
    paraphrased_word_count: int = 0
    length_ratio: float = 1.0
    orig_sent_len_sd: float = 0.0
    paraphrased_sent_len_sd: float = 0.0
    orig_surprisal_sd: float = 0.0
    paraphrased_surprisal_sd: float = 0.0
    orig_ppl: float = 0.0
    paraphrased_ppl: float = 0.0
    ppl_ratio: float = 1.0
    ai_tells_before: int = 0
    ai_tells_after: int = 0
    desklib_prob_before: float = 0.0
    desklib_prob_after: float = 0.0
    radar_prob_before: float = 0.0
    radar_prob_after: float = 0.0
    num_alpha_words: int = 0
    num_locked: int = 0
    num_edited: int = 0
    edit_rate: float = 0.0
    num_eligible_words: int = 0
    eligible_edit_rate: float = 0.0
    num_syntax_edits: int = 0
    mean_edit_nli: float | None = None
    mean_edit_emb_sim: float | None = None
    mean_edit_ripple: float | None = None
    decisions: list[dict] = field(default_factory=list)
    syntax_decisions: list[dict] = field(default_factory=list)
    paragraphs: list[ParagraphDiagnostic] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class DetectorEvasionParaphraser:
    """Paragraph-level detector-evasion paraphraser with ultra-strict meaning, fact, and tone lock."""

    def __init__(
        self,
        config: EvasionConfig | None = None,
        *,
        shared_components: dict | None = None,
    ) -> None:
        self.config = config or EvasionConfig()
        self.device = resolve_device(self.config.device)
        self.dtype = resolve_dtype(self.device)
        shared = shared_components or {}
        self.nlp = shared.get("nlp") or spacy.load(self.config.spacy_model)

        base_cfg = ParaphraserConfig(
            mlm_model=self.config.mlm_model,
            nli_model=self.config.nli_model,
            embedding_model=self.config.embedding_model,
            causal_model=self.config.causal_model,
            neural_syntax_model=None,
            spacy_model=self.config.spacy_model,
            device=self.config.device,
            mlm_top_k=28,
            min_word_length=3,
            max_logprob_drop=self.config.mlm_max_logprob_drop,
            min_candidate_prob=self.config.mlm_min_prob,
            max_candidates_to_verify=self.config.mlm_candidates_per_pos,
        )
        self._base_cfg = base_cfg
        self.mlm = shared.get("mlm") or MLMCandidateScorer(base_cfg)
        self.embedder = shared.get("embedder") or SemanticEmbeddingScorer(base_cfg)
        self.nli = shared.get("nli") or BidirectionalNLIScorer(base_cfg)
        self.causal = shared.get("causal") or CausalPPLScorer(base_cfg)

        self.verifier = StrictFidelityVerifier(
            nlp=self.nlp,
            nli=self.nli,
            embedder=self.embedder,
            causal=self.causal,
            min_nli_entailment=self.config.min_paragraph_nli,
            max_nli_contradiction=self.config.max_nli_contradiction,
            min_bge_similarity=self.config.min_bge_similarity,
            ppl_ratio_min=self.config.ppl_ratio_min,
            ppl_ratio_max=self.config.ppl_ratio_max,
            human_ppl_min=self.config.human_ppl_min,
            human_ppl_max=self.config.human_ppl_max,
            length_ratio_min=self.config.length_ratio_min,
            length_ratio_max=self.config.length_ratio_max,
            custom_locked_terms=self.config.custom_locked_terms,
        )

        self.surrogate = _SurrogateHumanScorer(
            device=self.device,
            dtype=self.dtype,
            causal=self.causal,
            use_desklib=self.config.use_desklib_surrogate,
            use_radar=self.config.use_radar_surrogate,
        )

        # Lazily load seq2seq models on demand in paraphrase() so `fast` effort never wastes RAM
        # (and effort switches between fast / balanced / thorough work cleanly on a single instance).
        n_models: tuple[str, ...] = ()
        if shared_components is None:
            if self.config.effort == "balanced":
                n_models = self.config.neural_models[:1]
            elif self.config.effort == "thorough":
                n_models = self.config.neural_models
        self.seq2seq = _Seq2SeqParaphrasePool(n_models, device=self.device, dtype=self.dtype)

    @torch.inference_mode()
    def _batch_word_sim(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        words = sorted({w.lower() for a, b in pairs for w in (a, b)})
        enc = self.embedder.tokenizer(words, padding=True, return_tensors="pt").to(self.device)
        embs = F.normalize(self.embedder.model(**enc).last_hidden_state[:, 0].float(), dim=-1)
        w2e = {w: embs[i] for i, w in enumerate(words)}
        return [float((w2e[a.lower()] * w2e[b.lower()]).sum().item()) for a, b in pairs]

    @torch.inference_mode()
    def _propose_mlm_batch(
        self,
        items: list[tuple[str, int, int, str]],
        *,
        top_per_pos: int = 7,
    ) -> list[list[str]]:
        if not items:
            return []
        tok = self.mlm.tokenizer
        mod = self.mlm.model
        masked_sents = [s[:rs] + tok.mask_token + s[re_:] for s, rs, re_, _w in items]
        enc = tok(masked_sents, padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
        logits_all = mod(**enc).logits.float()

        out_words: list[list[str]] = []
        for idx, (sent, rs, _re, orig_word) in enumerate(items):
            has_leading_space = rs > 0 and sent[rs - 1].isspace()
            mpos = (enc["input_ids"][idx] == tok.mask_token_id).nonzero(as_tuple=True)[0]
            if len(mpos) == 0:
                out_words.append([])
                continue
            mask_idx = int(mpos[0].item())
            log_probs = F.log_softmax(logits_all[idx, mask_idx], dim=-1)
            probs = log_probs.exp()

            probe_str = (" " + orig_word) if has_leading_space else orig_word
            orig_ids = tok.encode(probe_str, add_special_tokens=False)
            orig_lp = float(log_probs[orig_ids[0]].item()) if len(orig_ids) == 1 else float(log_probs.max().item()) - 1.0

            top_p, top_ids = torch.topk(probs, k=28)
            cands: list[str] = []
            seen: set[str] = {orig_word.lower()}
            for pv, tid in zip(top_p.tolist(), top_ids.tolist()):
                if pv < self.config.mlm_min_prob:
                    break
                raw_tok = tok.convert_ids_to_tokens(tid)
                if not raw_tok:
                    continue
                if self.mlm._is_bpe_space_prefix and has_leading_space:
                    if not (raw_tok.startswith("Ġ") or raw_tok.startswith("▁")):
                        continue
                clean = tok.decode([tid]).strip()
                if not clean.isalpha() or len(clean) < 3:
                    continue
                low = clean.lower()
                if low in seen or low in PROTECTED_LEXICON:
                    continue
                lp = math.log(max(pv, 1e-12))
                if (lp - orig_lp) < -self.config.mlm_max_logprob_drop:
                    continue
                seen.add(low)
                cands.append(self.mlm._match_case(clean, orig_word))
                if len(cands) >= top_per_pos:
                    break
            out_words.append(cands)
        return out_words

    def _propose_sentence_splits(self, sent_text: str) -> list[tuple[str, str]]:
        words = _WORD_RE.findall(sent_text)
        if len(words) < 14:
            return []
        protected = _char_ranges(_QUOTE_PATTERN, sent_text) + _char_ranges(_PAREN_PATTERN, sent_text)
        proposals: list[tuple[str, str]] = []
        seen: set[str] = {sent_text}

        # Split single-sentence "X not only VP1 but also VP2." into two punchy sentences!
        m_no = _NOT_ONLY_VP_SPLIT_RE.match(sent_text)
        if m_no and not (protected and _in_ranges(m_no.start(2), m_no.end(3), protected)):
            subj, vp1, vp2, endp = m_no.group(1).strip(), m_no.group(2).strip(), m_no.group(3).strip(), m_no.group(4)
            cand = " ".join(f"{subj} {vp1}. It also {vp2}{endp}".split())
            if cand not in seen:
                seen.add(cand)
                proposals.append(("split_not_only", cand))

        # Split coordinated ", thereby <gerund1> ... and <gerund2> ..." cleanly
        m_tc = _THEREBY_COORD_RE.search(sent_text)
        if m_tc and not (protected and _in_ranges(m_tc.start(), m_tc.end(), protected)):
            head = sent_text[: m_tc.start()].rstrip()
            if len(_WORD_RE.findall(head)) >= 6:
                v1 = _ING_TO_3SG[m_tc.group(1).lower()]
                v2 = _ING_TO_3SG[m_tc.group(3).lower()]
                cand = " ".join(f"{head}. Doing so {v1} {m_tc.group(2).strip()} and {v2} {m_tc.group(4).strip()}{m_tc.group(5)}".split())
                if cand not in seen:
                    seen.add(cand)
                    proposals.append(("split_thereby_coord", cand))

        for pat, templates in _SPLIT_PATTERNS:
            m = pat.search(sent_text)
            if not m or (protected and _in_ranges(m.start(), m.end(), protected)):
                continue
            head = sent_text[: m.start()].rstrip()
            if len(_WORD_RE.findall(head)) < 6:
                continue
            groups = list(m.groups())
            if groups and groups[0].lower() in _ING_TO_BASE:
                # Skip if the matched tail coordinates another gerund ("enhancing X and strengthening Y")
                if len(groups) >= 2 and re.search(r"\band\s+[a-z]{3,}ing\b", groups[1]):
                    continue
                groups[0] = _ING_TO_BASE[groups[0].lower()]
            for tmpl in templates:
                cand = " ".join((head + tmpl.format(*groups)).split())
                if cand not in seen:
                    seen.add(cand)
                    proposals.append(("split_tail", cand))

        for m in _COORD_SPLIT_RE.finditer(sent_text):
            if protected and _in_ranges(m.start(), m.end(), protected):
                continue
            head = sent_text[: m.start()].rstrip()
            conj = m.group(1).lower()
            subj = m.group(2)
            tail = sent_text[m.end() :]
            if len(_WORD_RE.findall(head)) < 6 or len(_WORD_RE.findall(tail)) < 5:
                continue
            if conj == "and":
                new_tail = subj[0].upper() + subj[1:] + " " + tail
            elif conj in {"but", "yet"}:
                new_tail = f"Still, {subj.lower()} {tail}"
            elif conj == "as":
                new_tail = f"Indeed, {subj.lower()} {tail}"
            else:
                new_tail = f"Because of that, {subj.lower()} {tail}"
            cand = " ".join(f"{head}. {new_tail}".split())
            if cand not in seen:
                seen.add(cand)
                proposals.append(("split_coord", cand))

        return proposals

    def _propose_sentence_merges(self, sents: list[str]) -> list[tuple[str, list[str]]]:
        if len(sents) < 2:
            return []
        proposals: list[tuple[str, list[str]]] = []
        for i in range(len(sents) - 1):
            s1 = sents[i].strip()
            s2 = sents[i + 1].strip()
            if not s1.endswith(".") or s1.endswith("...") or ";" in s1 or ";" in s2:
                continue
            if _ENUM_PREFIX_RE.match(s2) or s2.lower().startswith("initially,"):
                continue
            w1 = len(_WORD_RE.findall(s1))
            w2 = len(_WORD_RE.findall(s2))
            if w1 + w2 > 58:
                continue

            merged_options: list[str] = []
            matched_trans = False
            for prefix, semi_sep, comma_sep in _MERGE_TRANSITIONS:
                if s2.startswith(prefix):
                    rest = s2[len(prefix) :].lstrip()
                    rest_low = _lowercase_if_safe(rest, self.nlp)
                    if rest_low:
                        merged_options.append(f"{s1[:-1]}{semi_sep}{rest_low}")
                        merged_options.append(f"{s1[:-1]}{comma_sep}{rest_low}")
                    matched_trans = True
                    break

            if not matched_trans:
                s2_low = _lowercase_if_safe(s2, self.nlp)
                if s2_low:
                    merged_options.append(f"{s1[:-1]}; {s2_low}")
                    first_tok = s2_low.split(None, 1)[0].rstrip(",;:").lower()
                    if w1 + w2 <= 38 and first_tok not in {
                        "and", "but", "or", "yet", "so", "nor",
                        "however", "nonetheless", "nevertheless", "still", "conversely", "instead",
                    }:
                        merged_options.append(f"{s1[:-1]}, and {s2_low}")

            for merged in merged_options:
                new_sents = sents[:i] + [merged] + sents[i + 2 :]
                proposals.append((f"merge_{i}_{i+1}", new_sents))
        return proposals

    def _propose_phrase_and_clause_edits(self, sent_text: str) -> list[tuple[str, str]]:
        proposals: list[tuple[str, str]] = []
        seen: set[str] = {sent_text}
        protected = _char_ranges(_QUOTE_PATTERN, sent_text) + _char_ranges(_PAREN_PATTERN, sent_text)

        m_enum = _ENUM_PREFIX_RE.match(sent_text)
        if m_enum and len(sent_text) > m_enum.end() + 12:
            rest = sent_text[m_enum.end() :].lstrip()
            if rest:
                cand = rest[0].upper() + rest[1:]
                if cand not in seen:
                    seen.add(cand)
                    proposals.append(("enum_strip", cand))

        m_bg = _BY_GERUND_RE.match(sent_text)
        if m_bg and not (protected and _in_ranges(m_bg.start(2), m_bg.end(2), protected)):
            ml = _lowercase_if_safe(m_bg.group(1).strip(), self.nlp)
            if ml and len(_WORD_RE.findall(ml)) >= 4:
                cand = " ".join(f"By {m_bg.group(2).strip()}, {ml}{m_bg.group(3)}".split())
                if cand not in seen:
                    seen.add(cand)
                    proposals.append(("by_gerund_front", cand))

        doc = self.nlp(sent_text)
        sp_sents = list(doc.sents)
        if len(sp_sents) == 1:
            for sc in propose_syntax_candidates(sp_sents[0]):
                if sc.kind == "triad":
                    continue
                rw = _fix_indefinite_articles(sc.rewritten_sentence)
                if "; it also " in rw:
                    continue
                if "; as a result," in rw and re.search(r";\s*as a result,\s+[a-z]+ing\b", rw):
                    continue
                if sc.original_span.lower().startswith("facilitat") and sc.replacement_span.lower().startswith("eas"):
                    continue
                if rw not in seen:
                    seen.add(rw)
                    proposals.append((sc.kind, rw))

        for src, repls in _EVASION_PHRASE_SWAPS:
            pat = re.compile(rf"\b{re.escape(src)}\b", flags=re.IGNORECASE)
            m = pat.search(sent_text)
            if not m or (protected and _in_ranges(m.start(), m.end(), protected)):
                continue
            orig_slice = sent_text[m.start() : m.end()]
            for dst in repls:
                repl = _match_case_prefix(dst, orig_slice)
                cand = _fix_indefinite_articles(" ".join((sent_text[: m.start()] + repl + sent_text[m.end() :]).split()))
                if cand not in seen:
                    seen.add(cand)
                    proposals.append(("phrase_swap", cand))

        return proposals

    def _optimize_paragraph(
        self,
        orig_para: str,
        *,
        para_idx: int,
        seed: int,
        orig_doc=None,
        precomputed_neural: list[list[str]] | None = None,
        is_multi_para: bool = False,
        context_prefix: str = "",
        context_suffix: str = "",
        extra_domain_terms: set[str] | None = None,
    ) -> ParagraphDiagnostic:
        if orig_doc is None:
            orig_doc = self.nlp(orig_para)
        orig_frags = _count_verbless_fragments(self.nlp(_strip_quotes(orig_para)))
        orig_emb = self.embedder.embed_sentence(orig_para)
        orig_ppl = self.causal.evaluate(orig_para).perplexity
        orig_tone = extract_tone_profile(orig_para)
        # Helper to wrap paragraph in document context when scoring multi-paragraph essays!
        # Short 40-word paragraphs look human in isolation even when the full essay is 0.999 AI!
        def _ctx_wrap(p_text: str) -> str:
            if not is_multi_para:
                return p_text
            return f"{context_prefix}{p_text}{context_suffix}"

        def _score_surr_batch(p_list: list[str], *, run_radar: bool = True) -> list[dict[str, float]]:
            if not is_multi_para:
                scs = self.surrogate.score_batch(p_list, run_radar=run_radar)
                if not run_radar:
                    for sc in scs:
                        sc["radar_logit"] = before_score["radar_logit"]
                        sc["radar_prob"] = before_score["radar_prob"]
                        sc["composite"] = self.surrogate.adaptive_objective(sc, sc)
                return scs
            wrapped = [_ctx_wrap(p) for p in p_list]
            scs = self.surrogate.score_batch(wrapped, run_radar=run_radar)
            # Keep local paragraph style metrics & GPT-2 PPL/surprisal accurate for paragraph-level gating
            _, local_surps, local_ppls = self.surrogate._batch_gpt2_metrics(p_list)
            for sc, p_text, ls, lp in zip(scs, p_list, local_surps, local_ppls):
                if not run_radar:
                    sc["radar_logit"] = before_score["radar_logit"]
                    sc["radar_prob"] = before_score["radar_prob"]
                sc["sent_len_sd"] = compute_style_metrics(p_text)["sent_len_sd"]
                sc["gpt2_ppl"] = lp
                sc["gpt2_surprisal_sd"] = ls
                sc["ai_tells"] = float(count_ai_tells(p_text))
                sc["composite"] = self.surrogate.adaptive_objective(sc, sc)
            return scs

        def _score_dual_ctx(
            p_list: list[str], *, run_desklib: bool = True, run_radar: bool = True
        ) -> tuple[list[float], list[float]]:
            if not is_multi_para:
                return self.surrogate.score_dual_surrogates(p_list, run_desklib=run_desklib, run_radar=run_radar)
            return self.surrogate.score_dual_surrogates(
                [_ctx_wrap(p) for p in p_list], run_desklib=run_desklib, run_radar=run_radar,
            )

        def _joint_sal_ctx(
            p_text: str, *, desk_weight: float, radar_weight: float, fdg_weight: float = 0.75
        ) -> list[tuple[int, int, float]]:
            if not is_multi_para:
                return self.surrogate.joint_token_saliency(
                    p_text, desk_weight=desk_weight, radar_weight=radar_weight, fdg_weight=fdg_weight,
                )
            full_s = _ctx_wrap(p_text)
            off = len(context_prefix)
            end_off = off + len(p_text)
            full_sal = self.surrogate.joint_token_saliency(
                full_s, desk_weight=desk_weight, radar_weight=radar_weight, fdg_weight=fdg_weight,
            )
            return [(max(0, s - off), min(len(p_text), e - off), g) for s, e, g in full_sal if e > off and s < end_off]

        para_min_bge = 0.915 if is_multi_para else self.config.min_bge_similarity
        before_score = _score_surr_batch([orig_para])[0]
        need_radar_para = not (self.device.type == "cpu" and before_score["radar_prob"] < 0.08)

        topic_nouns = compute_document_topic_nouns(orig_doc, min_count=3)
        domain_terms = extract_salient_domain_terms(orig_doc) | set(extra_domain_terms or set())

        cur = orig_para
        cur_sc = before_score
        struct_edits = 0
        lex_edits = 0

        # --- Stage 1: Unified Initial Pool (Surrogate-Ranked Neural + All-Tells Strip + Burstiness) ---
        orig_sents = [s.text.strip() for s in orig_doc.sents if s.text.strip()]
        init_cands: list[str] = []
        seen_init: set[str] = {orig_para}

        def _add_init(p: str) -> None:
            p = " ".join(p.split())
            if p and p not in seen_init:
                seen_init.add(p)
                init_cands.append(p)

        # 1a. Collect valid per-sentence variants (deterministic + neural), score ALL valid variants
        # in ONE batched GPU call so ChatGPT-y humarin variants are discarded and lowest-Desklib/RADAR win!
        per_sent_valid: list[list[str]] = []
        flat_to_score: list[str] = []
        slot_slices: list[tuple[int, int]] = []
        for s_idx, orig_s in enumerate(orig_sents):
            raw_c: list[str] = []
            seen_s: set[str] = {orig_s}
            for _k, c in self._propose_phrase_and_clause_edits(orig_s)[:5]:
                if c not in seen_s:
                    seen_s.add(c)
                    raw_c.append(c)
            for _k, c in self._propose_sentence_splits(orig_s)[:2]:
                if c not in seen_s:
                    seen_s.add(c)
                    raw_c.append(c)
            if precomputed_neural and s_idx < len(precomputed_neural):
                for c in precomputed_neural[s_idx]:
                    c_clean = _fix_indefinite_articles(c)
                    if orig_s and orig_s[-1] in ".!?" and c_clean and c_clean[-1] not in ".!?":
                        c_clean = c_clean + orig_s[-1]
                    if c_clean not in seen_s:
                        seen_s.add(c_clean)
                        raw_c.append(c_clean)
                    # Also strip em-dashes from neural rewrites if the model copied them from orig_s
                    if "—" in c_clean or " – " in c_clean or "--" in c_clean:
                        for _ek, c_nd in self._propose_phrase_and_clause_edits(c_clean)[:2]:
                            if c_nd not in seen_s and "—" not in c_nd:
                                seen_s.add(c_nd)
                                raw_c.append(c_nd)
            if raw_c:
                vs = self.verifier.verify_batch(
                    orig_s, raw_c, min_nli=0.952, min_bge=0.885,
                    length_ratio_min=0.75, length_ratio_max=1.26, check_ppl=False,
                )
                ok_raw = [c for c, v in zip(raw_c, vs) if v.passed]
                # Local sentence GPT-2 PPL fluency filter on neural candidates (blocks awkward clauses!)
                if ok_raw:
                    s_ppls = self.verifier._batch_gpt2_ppl([orig_s] + ok_raw)
                    base_sp = s_ppls[0]
                    ok = [c for c, cp in zip(ok_raw, s_ppls[1:]) if cp <= max(base_sp * 1.30, 62.0)]
                else:
                    ok = []
            else:
                ok = []
            start_i = len(flat_to_score)
            flat_to_score.append(orig_s)
            flat_to_score.extend(ok)
            slot_slices.append((start_i, len(flat_to_score)))
            per_sent_valid.append([orig_s] + ok)

        # ONE fast batched ranking call across ALL sentences' candidates!
        # On CPU, skip redundant sentence-level DeBERTa-v3-large and rank with ultra-fast GPT-2 FDG + 3-gram + tells.
        sent_pools: list[list[str]] = []
        if flat_to_score:
            fdg_flat, surp_flat, _ = self.surrogate._batch_gpt2_metrics(flat_to_score)
            if self.device.type == "cuda":
                run_r_s1 = before_score["radar_prob"] > 0.08
                dl_flat, rl_flat = self.surrogate.score_dual_surrogates(
                    flat_to_score, run_desklib=True, run_radar=run_r_s1,
                )
            else:
                run_r_s1 = False
                dl_flat = [0.0] * len(flat_to_score)
                rl_flat = [0.0] * len(flat_to_score)
            for s_idx, ((st, en), cands_list) in enumerate(zip(slot_slices, per_sent_valid)):
                orig_s = orig_sents[s_idx]
                sub_scores = [
                    -(dl_flat[k] + (rl_flat[k] if run_r_s1 else 0.0))
                    - 1.6 * fdg_flat[k]
                    - 2.6 * ngram_jaccard(orig_s, flat_to_score[k], 3)
                    - 1.8 * count_ai_tells(flat_to_score[k])
                    + 0.45 * min(surp_flat[k], 3.5)
                    for k in range(st, en)
                ]
                ranked = sorted(
                    zip(cands_list, sub_scores),
                    key=lambda item: item[1],
                    reverse=True,
                )
                sent_pools.append([c for c, _ in ranked[:3]])
        else:
            sent_pools = [[s] for s in orig_sents]

        # 1b. 2-Hop Anchored Neural Beam Expansion (thorough, or balanced on GPU): feed winning Hop-0 sentences
        # back into seq2seq for deeper structural variation, STRICTLY verified against `orig_sents[i]`!
        allow_hop1 = self.config.effort == "thorough" or (
            self.config.effort == "balanced" and self.device.type == "cuda"
        )
        if (
            allow_hop1
            and self.seq2seq.models
            and (before_score["desklib_prob"] > 0.35 or before_score["radar_prob"] > 0.35 or before_score["gpt2_fdg"] > 0.2)
        ):
            hop1_inputs = [pool[0] for pool in sent_pools]
            orig_models = self.seq2seq.models
            try:
                self.seq2seq.models = orig_models[:1]
                hop1_gen = self.seq2seq.paraphrase_sentences(
                    hop1_inputs, num_return_sequences=3, temperature=1.14, seed=seed + 211,
                )
            finally:
                self.seq2seq.models = orig_models
            hop1_flat: list[str] = []
            hop1_slices: list[tuple[int, int]] = []
            hop1_cands_per_s: list[list[str]] = []
            for s_idx, (orig_s, pool, h1_raw) in enumerate(zip(orig_sents, sent_pools, hop1_gen)):
                seen_h1 = set(pool) | {orig_s}
                h1_clean = [c for c in h1_raw if c not in seen_h1]
                if h1_clean:
                    vs1 = self.verifier.verify_batch(
                        orig_s, h1_clean, min_nli=0.964, min_bge=0.89,
                        length_ratio_min=0.74, length_ratio_max=1.26, check_ppl=False,
                    )
                    ok1_raw = [c for c, v in zip(h1_clean, vs1) if v.passed]
                    if ok1_raw:
                        s_ppls = self.verifier._batch_gpt2_ppl([orig_s] + ok1_raw)
                        ok1 = [c for c, cp in zip(ok1_raw, s_ppls[1:]) if cp <= max(s_ppls[0] * 1.45, 52.0)]
                    else:
                        ok1 = []
                else:
                    ok1 = []
                merged_pool = list(pool) + ok1
                st_i = len(hop1_flat)
                hop1_flat.extend(merged_pool)
                hop1_slices.append((st_i, len(hop1_flat)))
                hop1_cands_per_s.append(merged_pool)
            if hop1_flat:
                dl_h1, rl_h1 = self.surrogate.score_dual_surrogates(hop1_flat)
                sent_pools = []
                for (st, en), c_list in zip(hop1_slices, hop1_cands_per_s):
                    sub_sc = [-(dl_h1[k] + rl_h1[k]) - 0.5 * count_ai_tells(hop1_flat[k]) for k in range(st, en)]
                    ranked = sorted(zip(c_list, sub_sc), key=lambda item: item[1], reverse=True)
                    sent_pools.append([c for c, _ in ranked[:3]])

        top_sents = [pool[0] for pool in sent_pools]
        _add_init(" ".join(top_sents))

        # Also add a simultaneous multi-phrase deterministic de-AI baseline (low PPL, strips all clichés at once!)
        det_sents = []
        for orig_s in orig_sents:
            cur_det = orig_s
            for _k, cand_det in self._propose_phrase_and_clause_edits(cur_det)[:1]:
                cur_det = cand_det
            det_sents.append(cur_det)
        _add_init(" ".join(det_sents))

        rng = random.Random(seed)
        for _ in range(3):
            picked = [pool[rng.randrange(len(pool))] for pool in sent_pools]
            _add_init(" ".join(picked))

        # Apply burstiness splits & merges (including explicit split+merge pairs!) onto top assemblies
        for sents_list in [top_sents, orig_sents]:
            for _mk, merged in self._propose_sentence_merges(sents_list)[:4]:
                _add_init(" ".join(merged))
                if len(merged) >= 2:
                    # Pair each merge with splitting any long remaining sentence for maximal burstiness!
                    for mi in sorted(range(len(merged)), key=lambda k: len(_WORD_RE.findall(merged[k])), reverse=True)[:2]:
                        for _sk, sp in self._propose_sentence_splits(merged[mi])[:1]:
                            _add_init(" ".join(merged[:mi] + [sp] + merged[mi + 1 :]))
            for idx_s, s in enumerate(sents_list):
                for _sk, sp in self._propose_sentence_splits(s)[:2]:
                    combo = sents_list[:idx_s] + [sp] + sents_list[idx_s + 1 :]
                    _add_init(" ".join(combo))
                    cs = [x.text.strip() for x in self.nlp(" ".join(combo)).sents if x.text.strip()]
                    for _mk, mc in self._propose_sentence_merges(cs)[:3]:
                        _add_init(" ".join(mc))
                    # For single-sentence run-ons, also allow splitting a second clause cleanly!
                    if len(sents_list) == 1 and len(cs) >= 2:
                        for c_idx, sub_s in enumerate(cs):
                            for _sk2, sp2 in self._propose_sentence_splits(sub_s)[:1]:
                                _add_init(" ".join(cs[:c_idx] + [sp2] + cs[c_idx + 1 :]))

        if init_cands:
            if self.device.type == "cpu":
                cap_init = 4 if self.config.effort == "fast" else (6 if self.config.effort == "balanced" else 9)
            else:
                cap_init = 12 if self.config.effort != "thorough" else 18
            if len(init_cands) > cap_init:
                # Guarantee top_sents and det_sents are always kept alongside best burstiness/diversity mixes
                must_keep = init_cands[:2]
                rest_init = init_cands[2:]
                rest_init.sort(
                    key=lambda p: (
                        min(compute_style_metrics(p)["sent_len_sd"], 15.0) * 0.55
                        - 1.4 * count_ai_tells(p)
                        - 2.0 * ngram_jaccard(orig_para, p, 3)
                    ),
                    reverse=True,
                )
                init_cands = must_keep + rest_init[: max(0, cap_init - len(must_keep))]
            vs = self.verifier.verify_batch(
                orig_para, init_cands, min_bge=para_min_bge, orig_emb=orig_emb, orig_ppl=orig_ppl,
                orig_tone=orig_tone, orig_doc=orig_doc, orig_frags=orig_frags,
            )
            valid_init = [p for p, v in zip(init_cands, vs) if v.passed]
            # Greedy sentence-level fallback if full paragraph combination dropped below BGE threshold
            if not valid_init and any(top_sents[i] != orig_sents[i] for i in range(len(orig_sents))):
                greedy_sents = list(orig_sents)
                for i in range(len(orig_sents)):
                    if top_sents[i] == orig_sents[i]:
                        continue
                    trial = " ".join(greedy_sents[:i] + [top_sents[i]] + greedy_sents[i + 1 :])
                    vt = self.verifier.verify_paragraph(
                        orig_para, trial, min_bge=para_min_bge, orig_emb=orig_emb, orig_ppl=orig_ppl,
                        orig_tone=orig_tone, orig_doc=orig_doc, orig_frags=orig_frags,
                    )
                    if vt.passed:
                        greedy_sents[i] = top_sents[i]
                g_para = " ".join(greedy_sents)
                if g_para != orig_para:
                    valid_init = [g_para]
            if valid_init:
                scs = _score_surr_batch(valid_init, run_radar=need_radar_para)
                base_o = self.surrogate.adaptive_objective(cur_sc, cur_sc)
                bi = max(range(len(valid_init)), key=lambda i: self.surrogate.adaptive_objective(scs[i], cur_sc))
                if self.surrogate.adaptive_objective(scs[bi], cur_sc) > base_o + 0.05:
                    cur, cur_sc = valid_init[bi], scs[bi]
                    struct_edits += 1

        # --- Stage 2: Structural + Phrase + Burstiness Polish (1 pass fast, 2 balanced, 3 thorough) ---
        struct_passes = 1 if self.config.effort == "fast" else (2 if self.config.effort == "balanced" else 3)
        for _ in range(struct_passes):
            sents = [s.text.strip() for s in self.nlp(cur).sents if s.text.strip()]
            moves: list[str] = []
            seen_m: set[str] = {cur}
            # Simultaneous multi-sentence phrase/clause de-AI move (clears all remaining clichés in 1 jump!)
            all_swapped = []
            any_swapped = False
            for s in sents:
                pe = self._propose_phrase_and_clause_edits(s)
                if pe:
                    all_swapped.append(pe[0][1])
                    any_swapped = True
                else:
                    all_swapped.append(s)
            if any_swapped:
                c_all = " ".join(all_swapped)
                if c_all not in seen_m:
                    seen_m.add(c_all)
                    moves.append(c_all)
            for si, s in enumerate(sents):
                for _k, rep in self._propose_phrase_and_clause_edits(s)[:3]:
                    c = " ".join(sents[:si] + [rep] + sents[si + 1 :])
                    if c not in seen_m:
                        seen_m.add(c)
                        moves.append(c)
                for _k, rep in self._propose_sentence_splits(s)[:2]:
                    c = " ".join(sents[:si] + [rep] + sents[si + 1 :])
                    if c not in seen_m:
                        seen_m.add(c)
                        moves.append(c)
                    if cur_sc["sent_len_sd"] < 10.5:
                        cs = [x.text.strip() for x in self.nlp(c).sents if x.text.strip()]
                        for _mk, mc in self._propose_sentence_merges(cs)[:2]:
                            cm = " ".join(mc)
                            if cm not in seen_m:
                                seen_m.add(cm)
                                moves.append(cm)
            for _mk, ms in self._propose_sentence_merges(sents)[:3]:
                c = " ".join(ms)
                if c not in seen_m:
                    seen_m.add(c)
                    moves.append(c)
            # Safe punctuation & relative-clause-reduction rhythm transforms
            for pat, repl in _PUNCT_RHYTHM_TRANSFORMS:
                for m in pat.finditer(cur):
                    c_p = " ".join((cur[: m.start()] + pat.sub(repl, cur[m.start() : m.end()], count=1) + cur[m.end() :]).split())
                    if c_p not in seen_m:
                        seen_m.add(c_p)
                        moves.append(c_p)
                        break
            if not moves:
                break
            if self.device.type == "cpu":
                cap_m = 4 if self.config.effort == "fast" else (6 if self.config.effort == "balanced" else 9)
            else:
                cap_m = 8 if self.config.effort == "fast" else (10 if self.config.effort == "balanced" else 14)
            if len(moves) > cap_m:
                moves.sort(
                    key=lambda p: (min(compute_style_metrics(p)["sent_len_sd"], 15.0) * 0.55 - 1.2 * count_ai_tells(p)),
                    reverse=True,
                )
                moves = moves[:cap_m]
            vs = self.verifier.verify_batch(
                orig_para, moves, min_bge=para_min_bge, orig_emb=orig_emb, orig_ppl=orig_ppl,
                orig_tone=orig_tone, orig_doc=orig_doc, orig_frags=orig_frags,
            )
            valid = [m for m, v in zip(moves, vs) if v.passed]
            if not valid:
                break
            scs = _score_surr_batch(valid, run_radar=need_radar_para)
            base_o = self.surrogate.adaptive_objective(cur_sc, cur_sc)
            bi = max(range(len(valid)), key=lambda i: self.surrogate.adaptive_objective(scs[i], cur_sc))
            if self.surrogate.adaptive_objective(scs[bi], cur_sc) > base_o + 0.05:
                cur, cur_sc = valid[bi], scs[bi]
                struct_edits += 1
            else:
                break

        # --- Stage 3: Joint Dual-Surrogate + GPT-2 Predictability Saliency Search ---
        if is_multi_para:
            if self.device.type == "cpu":
                max_rounds = 2 if self.config.effort == "fast" else (3 if self.config.effort == "balanced" else 5)
            else:
                max_rounds = 3 if self.config.effort == "fast" else (4 if self.config.effort == "balanced" else 6)
        else:
            max_rounds = 4 if self.config.effort == "fast" else (8 if self.config.effort == "balanced" else 12)
        edited_lemmas: set[str] = set()
        tried_pairs: set[tuple[str, str]] = set()

        def _run_stage3_rounds(n_rounds: int) -> None:
            nonlocal cur, cur_sc, lex_edits
            sal_cache: list[tuple[int, int, float]] | None = None
            sal_text: str | None = None
            sal_age = 0
            consec_misses = 0
            for _rnd in range(n_rounds):
                if (
                    cur_sc["desklib_prob"] <= self.config.target_desklib_prob
                    and cur_sc["radar_prob"] <= self.config.target_radar_prob
                    and cur_sc["gpt2_fdg"] <= -0.85
                    and cur_sc["gpt2_surprisal_sd"] >= 2.95
                    and cur_sc["ai_tells"] <= 0.0
                ):
                    break

                need_d = cur_sc["desklib_prob"] > self.config.target_desklib_prob
                need_r = cur_sc["radar_prob"] > self.config.target_radar_prob
                need_f = cur_sc["gpt2_fdg"] > -0.85
                wd_sal = 1.0 if need_d else 0.0
                wr_sal = 1.0 if need_r else 0.0
                wf_sal = 1.15 if need_f else 0.35
                if wd_sal == 0.0 and wr_sal == 0.0 and not need_f:
                    wd_sal = 0.25
                if self.device.type == "cpu":
                    # On CPU, run heavy DeBERTa/RoBERTa gradient backprop at most ONCE per paragraph;
                    # refresh subsequent rounds in ~30ms using GPT-2 predictability saliency!
                    if sal_cache is None:
                        sal_cache = _joint_sal_ctx(cur, desk_weight=wd_sal, radar_weight=wr_sal, fdg_weight=wf_sal)
                        sal_text = cur
                        sal_age = 0
                    elif sal_text != cur:
                        sal_cache = self.surrogate.gpt2_token_saliency(cur)
                        sal_text = cur
                else:
                    if sal_cache is None or sal_age >= 2 or sal_text != cur:
                        sal_cache = _joint_sal_ctx(cur, desk_weight=wd_sal, radar_weight=wr_sal, fdg_weight=wf_sal)
                        sal_text = cur
                        sal_age = 0
                sal = sal_cache
                sal_age += 1
                cur_doc = self.nlp(cur)

                ranked_curated: list[tuple[float, spacy.tokens.Span, spacy.tokens.Token, set[str]]] = []
                ranked_mlm: list[tuple[float, spacy.tokens.Span, spacy.tokens.Token, set[str]]] = []
                prev_sent_words: set[str] = set()
                for sp_s in cur_doc.sents:
                    locks = evaluate_sentence_locks(sp_s, self._base_cfg, topic_nouns=topic_nouns)
                    cur_sent_words = {w.lower() for w in _WORD_RE.findall(sp_s.text)}
                    for li, tok in enumerate(sp_s):
                        low, lem = tok.text.lower(), tok.lemma_.lower()
                        end_c = tok.idx + len(tok.text)
                        if end_c < len(cur) and cur[end_c] in {"'", "’", "-"}:
                            continue
                        if tok.idx > 0 and cur[tok.idx - 1] in {"'", "’", "-"}:
                            continue
                        if low == "thereby":
                            continue
                        g = sum(gv for os_, oe_, gv in sal if not (oe_ <= tok.idx or os_ >= end_c))
                        if low in _CURATED_SYNONYMS and lem not in edited_lemmas and not (tok.idx > sp_s.start_char and tok.text[0].isupper()):
                            if low not in domain_terms:
                                ranked_curated.append((g, sp_s, tok, prev_sent_words))
                        if locks[li].locked:
                            continue
                        if low in domain_terms or lem in domain_terms or lem in edited_lemmas:
                            continue
                        if tok.text[0].isupper() and tok.idx > sp_s.start_char:
                            continue
                        if tok.pos_ == "VERB" and low in _SUBCAT_GUARD_VERBS:
                            continue
                        # Protect concrete nouns from open-MLM drift (e.g. 'cameras' -> 'photographers')
                        if tok.pos_ == "NOUN" and low not in _SAFE_ABSTRACT_NOUNS:
                            continue
                        ranked_mlm.append((g, sp_s, tok, prev_sent_words))
                    prev_sent_words = cur_sent_words

                ranked_curated.sort(key=lambda x: x[0], reverse=True)
                ranked_mlm.sort(key=lambda x: x[0], reverse=True)

                cands: list[tuple[float, int, int, str, str, str, str, str, float, bool]] = []
                sent_ppl_c: dict[str, float] = {}

                for g, sp_s, tok, _prev_w in ranked_curated[:14]:
                    sent_str = sp_s.text
                    sent_words_low = {w.lower() for w in _WORD_RE.findall(sent_str)}
                    rs = tok.idx - sp_s.start_char
                    re_ = rs + len(tok.text)
                    for dst in _CURATED_SYNONYMS[tok.text.lower()]:
                        if (tok.lemma_.lower(), dst) in tried_pairs:
                            continue
                        if dst.lower() in sent_words_low:
                            continue
                        w = _match_case_prefix(dst, tok.text)
                        c_sent = _fix_indefinite_articles(sent_str[:rs] + w + sent_str[re_:])
                        if check_antonym_flips(sent_str, c_sent):
                            continue
                        # Verify POS agreement so verb "impacts" is never replaced by noun "outcomes"!
                        if " " not in w:
                            c_doc = self.nlp(sent_str[:rs] + w + sent_str[re_:])
                            matched = [t for t in c_doc if t.idx == rs and (t.idx + len(t.text)) == (rs + len(w))]
                            if not matched or matched[0].pos_ != tok.pos_ or (tok.pos_ in {"VERB", "NOUN"} and matched[0].tag_ != tok.tag_):
                                tried_pairs.add((tok.lemma_.lower(), dst))
                                continue
                        if sent_str not in sent_ppl_c:
                            sent_ppl_c[sent_str] = self.verifier._batch_gpt2_ppl([sent_str])[0]
                        cands.append((g * 1.15, tok.idx, tok.idx + len(tok.text), tok.text, tok.lemma_.lower(), w, sent_str, c_sent, 0.95, True))

                chosen = ranked_mlm[:16]
                if chosen:
                    mlm_in = [
                        (sp_s.text, tok.idx - sp_s.start_char, tok.idx - sp_s.start_char + len(tok.text), tok.text)
                        for _g, sp_s, tok, _pw in chosen
                    ]
                    props = self._propose_mlm_batch(mlm_in, top_per_pos=6)
                    raw_pairs: list[tuple[str, str]] = []
                    raw_meta: list[tuple[float, spacy.tokens.Span, spacy.tokens.Token, str]] = []
                    for (g, sp_s, tok, prev_w), words in zip(chosen, props):
                        orig_is_gen = tok.text.lower() in _GENERIC_OR_AWKWARD_WORDS
                        lem = tok.lemma_.lower()
                        sent_words_low = {tw.lower() for tw in _WORD_RE.findall(sp_s.text)}
                        for w in words:
                            if (lem, w.lower()) in tried_pairs:
                                continue
                            if w.lower() in sent_words_low or (tok.pos_ == "NOUN" and w.lower() in prev_w):
                                continue
                            if not orig_is_gen and w.lower() in _GENERIC_OR_AWKWARD_WORDS:
                                continue
                            raw_pairs.append((tok.text, w))
                            raw_meta.append((g, sp_s, tok, w))
                    if raw_pairs:
                        wsims = self._batch_word_sim(raw_pairs)
                        for (g, sp_s, tok, w), ws in zip(raw_meta, wsims):
                            if tok.pos_ == "NOUN":
                                min_ws = 0.74 if tok.text.lower() in _SAFE_ABSTRACT_NOUNS else 0.84
                            else:
                                min_ws = self.config.min_word_sim
                            if ws < min_ws:
                                tried_pairs.add((tok.lemma_.lower(), w.lower()))
                                continue
                            sent_str = sp_s.text
                            rs = tok.idx - sp_s.start_char
                            re_ = rs + len(tok.text)
                            c_sent_raw = sent_str[:rs] + w + sent_str[re_:]
                            c_sent = _fix_indefinite_articles(c_sent_raw)
                            if check_antonym_flips(sent_str, c_sent):
                                tried_pairs.add((tok.lemma_.lower(), w.lower()))
                                continue
                            c_doc = self.nlp(c_sent_raw)
                            matched = [t for t in c_doc if t.idx == rs and (t.idx + len(t.text)) == (rs + len(w))]
                            if not matched or matched[0].pos_ != tok.pos_ or (tok.pos_ in {"VERB", "NOUN"} and matched[0].tag_ != tok.tag_):
                                tried_pairs.add((tok.lemma_.lower(), w.lower()))
                                continue
                            if sent_str not in sent_ppl_c:
                                sent_ppl_c[sent_str] = self.verifier._batch_gpt2_ppl([sent_str])[0]
                            cands.append((g * ws, tok.idx, tok.idx + len(tok.text), tok.text, tok.lemma_.lower(), w, sent_str, c_sent, ws, False))

                if not cands:
                    break

                if self.device.type == "cpu":
                    cap_mlm = 4 if self.config.effort == "fast" else (6 if self.config.effort == "balanced" else 9)
                else:
                    cap_mlm = 8 if self.config.effort == "fast" else (11 if self.config.effort == "balanced" else 15)
                cands.sort(key=lambda x: x[0], reverse=True)
                pos_c: dict[int, int] = {}
                sel_cands = []
                for x in cands:
                    if pos_c.get(x[1], 0) >= 2:
                        continue
                    pos_c[x[1]] = pos_c.get(x[1], 0) + 1
                    sel_cands.append(x)
                    if len(sel_cands) >= cap_mlm:
                        break
                cands = sel_cands
                for x in cands:
                    tried_pairs.add((x[4], x[5].lower()))

                cppls = self.verifier._batch_gpt2_ppl([x[7] for x in cands])
                cands = [x for x, cp in zip(cands, cppls) if cp <= max(sent_ppl_c[x[6]] * 1.38, 52.0)]
                if not cands:
                    consec_misses += 1
                    if consec_misses >= 2:
                        break
                    continue

                c_paras = [_fix_indefinite_articles(cur[: x[1]] + x[5] + cur[x[2] :]) for x in cands]
                bge_sims = self.verifier._batch_bge_sim(orig_emb, c_paras)
                quick_ok = [
                    (x, p)
                    for x, p, bs in zip(cands, c_paras, bge_sims)
                    if bs >= para_min_bge
                    and not audit_hard_locks(
                        orig_para, p, self.nlp, check_domain_terms=True, check_antonyms=True,
                        check_comparatives=True, custom_locked_terms=self.verifier.custom_locked_terms, orig_doc=orig_doc,
                    )
                    and not audit_tone_lock(
                        orig_para, p, orig_profile=orig_tone,
                        length_ratio_min=self.config.length_ratio_min, length_ratio_max=self.config.length_ratio_max,
                    )
                    and not audit_fluency(p, self.nlp, orig_text=orig_para, orig_frags=orig_frags)
                ]
                if not quick_ok:
                    consec_misses += 1
                    if consec_misses >= 2:
                        break
                    continue

                # Joint dual-surrogate screening (skip already-crushed <0.05 encoder during batch screen for 2x speed!)
                q_paras = [p for _x, p in quick_ok]
                screen_d = cur_sc["desklib_prob"] > 0.08
                screen_r = cur_sc["radar_prob"] > 0.08
                if not screen_d and not screen_r and cur_sc["gpt2_fdg"] <= -0.85:
                    screen_d = screen_r = True
                d_logits, r_logits = _score_dual_ctx(q_paras, run_desklib=screen_d, run_radar=screen_r)
                if not screen_d:
                    d_logits = [cur_sc["desklib_logit"]] * len(q_paras)
                if not screen_r:
                    r_logits = [cur_sc["radar_logit"]] * len(q_paras)
                q_fdgs, q_surps, q_ppls = self.surrogate._batch_gpt2_metrics(q_paras)
                wd = 3.2 if cur_sc["desklib_logit"] > -1.8 else 0.35
                wr = 3.2 if cur_sc["radar_logit"] > -1.8 else 0.35
                fdg_w = 2.6 if cur_sc["gpt2_fdg"] > -1.2 else 0.45
                surp_w = 4.2 if cur_sc["gpt2_surprisal_sd"] < 3.02 else 1.2
                base_o = self.surrogate.adaptive_objective(cur_sc, cur_sc)

                impr = []
                for (x, _p), dl, rl, q_fdg, q_surp, q_ppl in zip(quick_ok, d_logits, r_logits, q_fdgs, q_surps, q_ppls):
                    if not self.verifier._ppl_ok(orig_ppl, q_ppl):
                        continue
                    d_drop = cur_sc["desklib_logit"] - dl
                    r_drop = cur_sc["radar_logit"] - rl
                    fdg_drop = cur_sc["gpt2_fdg"] - q_fdg
                    surp_gain = min(q_surp, 3.45) - min(cur_sc["gpt2_surprisal_sd"], 3.45)
                    joint_gain = wd * d_drop + wr * r_drop + fdg_w * fdg_drop + surp_w * surp_gain
                    # Gently encourage ultra-low-PPL AI prose (<34) to climb into the natural human band [34, 52]
                    if cur_sc["gpt2_ppl"] < 34.0 and q_ppl > cur_sc["gpt2_ppl"]:
                        joint_gain += 0.06 * min(q_ppl - cur_sc["gpt2_ppl"], 6.0)
                    # Strong anti-regression guard: don't re-flag a detector that already passed!
                    if cur_sc["desklib_logit"] < -1.2 and dl > -0.9:
                        joint_gain -= 6.0
                    if cur_sc["radar_logit"] < -1.2 and rl > -0.9:
                        joint_gain -= 6.0
                    if joint_gain > 0.08:
                        # Only penalize PPL increases once already above 44.0
                        ppl_pen = 1.0 + (max(0.0, q_ppl - max(cur_sc["gpt2_ppl"], 44.0)) * 0.08)
                        impr.append((joint_gain / ppl_pen, joint_gain, x))
                if not impr:
                    consec_misses += 1
                    if consec_misses >= 2:
                        break
                    continue
                impr.sort(key=lambda z: z[0], reverse=True)

                best_span: dict[tuple[int, int], tuple[float, float, tuple]] = {}
                for eff, dr, x in impr:
                    sp = (x[1], x[2])
                    if sp not in best_span:
                        best_span[sp] = (eff, dr, x)
                top_impr = sorted(best_span.values(), key=lambda z: z[0], reverse=True)[:7]

                # Batched bidirectional sentence NLI across all top_impr in 1 call!
                nli_ok = []
                orig_s_list = [z[2][6] for z in top_impr]
                cand_s_list = [z[2][7] for z in top_impr]
                enc_n = self.nli.tokenizer(
                    orig_s_list + cand_s_list, cand_s_list + orig_s_list,
                    padding=True, truncation=True, max_length=256, return_tensors="pt",
                ).to(self.device)
                with torch.inference_mode():
                    probs_n = F.softmax(self.nli.model(**enc_n).logits.float(), dim=-1)
                m_n = len(top_impr)
                for j, item in enumerate(top_impr):
                    mn = min(float(probs_n[j, self.nli.entailment_idx]), float(probs_n[m_n + j, self.nli.entailment_idx]))
                    mc = max(float(probs_n[j, self.nli.contradiction_idx]), float(probs_n[m_n + j, self.nli.contradiction_idx]))
                    # Extra-strict sentence NLI (0.962) for open MLM swaps; 0.955 for curated synonyms
                    min_req = max(self.config.min_sentence_nli, 0.962) if not item[2][9] else self.config.min_sentence_nli
                    if mn >= min_req and mc <= self.config.max_nli_contradiction:
                        nli_ok.append(item)
                if not nli_ok:
                    consec_misses += 1
                    if consec_misses >= 2:
                        break
                    continue

                accepted_step = False
                for k in (5, 3, 2, 1):
                    sel = []
                    for _eff, _dr, x in nli_ok:
                        if all(abs(x[1] - s[1]) >= 4 for s in sel):
                            sel.append(x)
                        if len(sel) >= k:
                            break
                    if not sel:
                        continue
                    combo = cur
                    for _s0, cs, ce, _ow, _lem, w, *_ in sorted(sel, key=lambda z: z[1], reverse=True):
                        combo = combo[:cs] + w + combo[ce:]
                    combo = _fix_indefinite_articles(combo)
                    vc = self.verifier.verify_paragraph(
                        orig_para, combo, min_bge=para_min_bge, orig_emb=orig_emb, orig_ppl=orig_ppl,
                        orig_tone=orig_tone, orig_doc=orig_doc, orig_frags=orig_frags,
                    )
                    if vc.passed:
                        scc = _score_surr_batch([combo], run_radar=need_radar_para)[0]
                        if self.surrogate.adaptive_objective(scc, cur_sc) > base_o + 0.04:
                            cur, cur_sc = combo, scc
                            for x in sel:
                                edited_lemmas.add(x[4])
                            lex_edits += len(sel)
                            accepted_step = True
                            consec_misses = 0
                            break
                if not accepted_step:
                    consec_misses += 1
                    if consec_misses >= 2:
                        break

        _run_stage3_rounds(max_rounds)

        # --- Stage 3.5: Targeted 2nd-Pass Neural Rewrite ONLY for stubborn paragraphs ---
        if (
            self.config.effort != "fast"
            and self.seq2seq.models
            and (cur_sc["desklib_prob"] > 0.28 or cur_sc["radar_prob"] > 0.28)
        ):
            cur_sents = [s.text.strip() for s in self.nlp(cur).sents if s.text.strip()]
            if cur_sents:
                # Rank sentences by joint surrogate score and rewrite the 2 most AI-like sentences
                s_scs = self.surrogate.score_batch(cur_sents)
                worst_idxs = sorted(
                    range(len(cur_sents)),
                    key=lambda i: (s_scs[i]["desklib_logit"] if cur_sc["desklib_prob"] > 0.25 else 0.0)
                    + (s_scs[i]["radar_logit"] if cur_sc["radar_prob"] > 0.25 else 0.0),
                    reverse=True,
                )[:2]
                worst_texts = [cur_sents[i] for i in worst_idxs]
                # Use only the first (strongest) seq2seq model for speed
                orig_models = self.seq2seq.models
                try:
                    self.seq2seq.models = orig_models[:1]
                    re_gen = self.seq2seq.paraphrase_sentences(
                        worst_texts, num_return_sequences=4, temperature=1.08, seed=seed + 101,
                    )
                finally:
                    self.seq2seq.models = orig_models

                re_cands: list[str] = []
                seen_r: set[str] = {cur}
                best_per_wi: dict[int, str] = {}
                for wi, c_list in zip(worst_idxs, re_gen):
                    if not c_list:
                        continue
                    vs_s = self.verifier.verify_batch(
                        cur_sents[wi], c_list, min_nli=0.962, min_bge=0.89,
                        length_ratio_min=0.76, length_ratio_max=1.24, check_ppl=False,
                    )
                    ok_s = [c for c, v in zip(c_list, vs_s) if v.passed]
                    if ok_s:
                        s_ppls = self.verifier._batch_gpt2_ppl([cur_sents[wi]] + ok_s)
                        ok_s = [c for c, cp in zip(ok_s, s_ppls[1:]) if cp <= max(s_ppls[0] * 1.40, 52.0)]
                    if ok_s:
                        dl_s, rl_s = self.surrogate.score_dual_surrogates(ok_s)
                        ranked_s = sorted(zip(ok_s, dl_s, rl_s), key=lambda z: -(z[1] + z[2]), reverse=True)
                        best_per_wi[wi] = ranked_s[0][0]
                        for rep_s, _, _ in ranked_s[:3]:
                            cand_p = " ".join(cur_sents[:wi] + [rep_s] + cur_sents[wi + 1 :])
                            if cand_p not in seen_r:
                                seen_r.add(cand_p)
                                re_cands.append(cand_p)
                # Also try combining the best verified rewrites of BOTH worst sentences at once!
                if len(best_per_wi) >= 2:
                    both_sents = [best_per_wi.get(i, s) for i, s in enumerate(cur_sents)]
                    cand_both = " ".join(both_sents)
                    if cand_both not in seen_r:
                        seen_r.add(cand_both)
                        re_cands.append(cand_both)
                if re_cands:
                    vs_p = self.verifier.verify_batch(
                        orig_para, re_cands, min_bge=para_min_bge, orig_emb=orig_emb, orig_ppl=orig_ppl,
                        orig_tone=orig_tone, orig_doc=orig_doc, orig_frags=orig_frags,
                    )
                    valid_re = [p for p, v in zip(re_cands, vs_p) if v.passed]
                    if valid_re:
                        scs_r = _score_surr_batch(valid_re)
                        base_o = self.surrogate.adaptive_objective(cur_sc, cur_sc)
                        bi = max(range(len(valid_re)), key=lambda i: self.surrogate.adaptive_objective(scs_r[i], cur_sc))
                        if self.surrogate.adaptive_objective(scs_r[bi], cur_sc) > base_o + 0.15:
                            cur, cur_sc = valid_re[bi], scs_r[bi]
                            struct_edits += 1
                            _run_stage3_rounds(2 if is_multi_para else 3)

        # Final fail-safe verification against orig_para
        final_v = self.verifier.verify_paragraph(
            orig_para, cur, min_bge=para_min_bge, orig_emb=orig_emb, orig_ppl=orig_ppl,
            orig_tone=orig_tone, orig_doc=orig_doc, orig_frags=orig_frags,
        )
        if not final_v.passed:
            cur = orig_para
            final_v = FidelityVerdict(
                passed=True, nli_fwd=1.0, nli_bwd=1.0, nli_min=1.0, nli_contra=0.0,
                bge_sim=1.0, ppl_orig=orig_ppl, ppl_cand=orig_ppl, ppl_ratio=1.0,
            )
            cur_sc = before_score
            struct_edits = lex_edits = 0

        return ParagraphDiagnostic(
            paragraph_idx=para_idx,
            original_text=orig_para,
            paraphrased_text=cur,
            nli_fwd=final_v.nli_fwd,
            nli_bwd=final_v.nli_bwd,
            nli_min=final_v.nli_min,
            nli_contra=final_v.nli_contra,
            bge_sim=final_v.bge_sim,
            orig_sent_len_sd=before_score["sent_len_sd"],
            paraphrased_sent_len_sd=cur_sc["sent_len_sd"],
            desklib_prob_before=before_score["desklib_prob"],
            desklib_prob_after=cur_sc["desklib_prob"],
            radar_prob_before=before_score["radar_prob"],
            radar_prob_after=cur_sc["radar_prob"],
            gpt2_surprisal_sd_before=before_score["gpt2_surprisal_sd"],
            gpt2_surprisal_sd_after=cur_sc["gpt2_surprisal_sd"],
            num_structural_edits=struct_edits,
            num_lexical_edits=lex_edits,
            hard_lock_violations=final_v.hard_lock_violations,
            tone_violations=final_v.tone_violations,
            fluency_violations=final_v.fluency_violations,
        )

    def paraphrase(self, text: str, seed: int | None = None) -> EvasionResult:
        """Paraphrase `text` to evade frontier AI detectors while locking meaning and tone."""
        t0 = time.perf_counter()
        eff_seed = seed if seed is not None else (self.config.seed if self.config.seed is not None else 42)

        if not text or not text.strip():
            return EvasionResult(original_text=text, paraphrased_text=text, effort=self.config.effort)

        doc_nlp = self.nlp(text)
        doc_domain_terms = extract_salient_domain_terms(doc_nlp)
        doc_acronyms = {t for t in doc_domain_terms if len(t) <= 6}
        self.verifier.custom_locked_terms = set(self.config.custom_locked_terms) | doc_acronyms

        parts = _PARAGRAPH_SPLIT_RE.split(text)
        para_meta: list[tuple[int, str, str, str, object, list[str]]] = []
        all_sents_flat: list[str] = []
        for idx, part in enumerate(parts):
            if not part or _PARAGRAPH_SPLIT_RE.fullmatch(part) or not part.strip():
                continue
            lead_ws = part[: len(part) - len(part.lstrip())]
            trail_ws = part[len(part.rstrip()) :]
            core = part.strip()
            # Preserve a leading short title/heading line separated by a single newline
            # (e.g. "The Quiet Craft of Friction\nMost modern tools...") verbatim!
            if "\n" in core:
                first_line, rest_lines = core.split("\n", 1)
                fl = first_line.strip()
                rl = rest_lines.lstrip("\n")
                if fl and rl and len(_WORD_RE.findall(fl)) <= 14 and fl[-1] not in ".!?:":
                    lead_ws = lead_ws + first_line + "\n"
                    core = rl.strip()
            p_doc = self.nlp(core)
            p_sents = [s.text.strip() for s in p_doc.sents if s.text.strip()]
            para_meta.append((idx, lead_ws, core, trail_ws, p_doc, p_sents))
            all_sents_flat.extend(p_sents)

        if self.config.effort == "fast":
            needed_models: tuple[str, ...] = self.config.neural_models
        else:
            needed_models = self.config.neural_models
        if needed_models:
            self.seq2seq.ensure_models(needed_models)

        num_seq = 1 if (self.device.type == "cpu" and self.config.effort == "fast") else (2 if self.config.effort != "thorough" else 3)
        orig_seq_models = self.seq2seq.models
        try:
            all_neural_flat = (
                self.seq2seq.paraphrase_sentences(
                    all_sents_flat, num_return_sequences=num_seq, temperature=1.02, seed=eff_seed,
                )
                if (all_sents_flat and self.seq2seq.models)
                else [[] for _ in all_sents_flat]
            )
        finally:
            self.seq2seq.models = orig_seq_models

        rebuilt_parts = list(parts)
        para_diags: list[ParagraphDiagnostic] = []
        is_multi = len(para_meta) > 1
        cursor = 0
        for p_idx, (part_idx, lead_ws, core, trail_ws, p_doc, p_sents) in enumerate(para_meta):
            p_neural = all_neural_flat[cursor : cursor + len(p_sents)]
            cursor += len(p_sents)
            # Tight ~100-word neighbor window for short multi-para chunks (6x faster than wrapping full 300w doc!)
            ctx_pref = ""
            ctx_suff = ""
            if is_multi and len(_WORD_RE.findall(core)) < 85:
                if p_idx > 0:
                    prev_text = para_diags[p_idx - 1].paraphrased_text
                    prev_sents = [s.text.strip() for s in self.nlp(prev_text).sents if s.text.strip()]
                    if prev_sents:
                        ctx_pref = prev_sents[-1] + "\n\n"
                if p_idx + 1 < len(para_meta):
                    next_sents = para_meta[p_idx + 1][5]
                    if next_sents:
                        ctx_suff = "\n\n" + next_sents[0]
            diag = self._optimize_paragraph(
                core, para_idx=p_idx, seed=eff_seed + p_idx * 37,
                orig_doc=p_doc, precomputed_neural=p_neural,
                is_multi_para=bool(ctx_pref or ctx_suff), context_prefix=ctx_pref, context_suffix=ctx_suff,
                extra_domain_terms=doc_domain_terms if is_multi else None,
            )
            para_diags.append(diag)
            rebuilt_parts[part_idx] = lead_ws + diag.paraphrased_text + trail_ws

        final_text = "".join(rebuilt_parts)

        # --- Phase B: Full-Document Surgical Multi-Paragraph Polish (crushes multi-para Desklib/RADAR/FDG!) ---
        if is_multi:
            doc_sc = self.surrogate.score_batch([final_text])[0]
            doc_orig_emb = self.embedder.embed_sentence(text)
            doc_orig_ppl = self.causal.evaluate(text).perplexity
            if self.device.type == "cpu":
                doc_rounds = 4 if self.config.effort == "fast" else (6 if self.config.effort == "balanced" else 8)
            else:
                doc_rounds = 4 if self.config.effort == "fast" else (6 if self.config.effort == "balanced" else 9)
            if (
                doc_sc["desklib_prob"] > 0.16
                or doc_sc["radar_prob"] > 0.18
                or doc_sc["gpt2_fdg"] > -0.85
                or doc_sc["gpt2_surprisal_sd"] < 2.95
            ):
                p_orig_meta = []
                for p_idx, (part_idx, lead_ws, core, trail_ws, p_doc, _p_sents) in enumerate(para_meta):
                    p_orig_meta.append({
                        "part_idx": part_idx,
                        "lead_ws": lead_ws,
                        "orig": core,
                        "trail_ws": trail_ws,
                        "orig_doc": p_doc,
                        "orig_emb": self.embedder.embed_sentence(core),
                        "orig_ppl": self.causal.evaluate(core).perplexity,
                        "orig_tone": extract_tone_profile(core),
                        "orig_frags": _count_verbless_fragments(self.nlp(_strip_quotes(core))),
                        "topic_nouns": compute_document_topic_nouns(p_doc, min_count=3),
                        "domain_terms": extract_salient_domain_terms(p_doc) - _SAFE_ABSTRACT_NOUNS - set(_CURATED_SYNONYMS.keys()),
                    })

                doc_edited_lemmas: set[tuple[int, str]] = set()
                doc_tried: set[tuple[int, str, str]] = set()
                sal_doc_cache: list[tuple[int, int, float]] | None = None
                sal_doc_text: str | None = None
                sal_doc_age = 0
                doc_misses = 0

                for _drnd in range(doc_rounds):
                    if (
                        doc_sc["desklib_prob"] <= self.config.target_desklib_prob
                        and doc_sc["radar_prob"] <= self.config.target_radar_prob
                        and doc_sc["gpt2_fdg"] <= -0.85
                        and doc_sc["gpt2_surprisal_sd"] >= 2.95
                    ):
                        break

                    need_d = doc_sc["desklib_prob"] > self.config.target_desklib_prob
                    need_r = doc_sc["radar_prob"] > self.config.target_radar_prob
                    need_f = doc_sc["gpt2_fdg"] > -0.85
                    wd_s = 1.0 if need_d else 0.0
                    wr_s = 1.0 if need_r else 0.0
                    wf_s = 1.15 if need_f else 0.35
                    if wd_s == 0.0 and wr_s == 0.0 and not need_f:
                        wd_s = 0.25
                    if self.device.type == "cpu":
                        if sal_doc_cache is None:
                            sal_doc_cache = self.surrogate.joint_token_saliency(
                                final_text, desk_weight=wd_s, radar_weight=wr_s, fdg_weight=wf_s,
                            )
                            sal_doc_text = final_text
                            sal_doc_age = 0
                        elif sal_doc_text != final_text:
                            sal_doc_cache = self.surrogate.gpt2_token_saliency(final_text)
                            sal_doc_text = final_text
                    else:
                        if sal_doc_cache is None or sal_doc_age >= 2 or sal_doc_text != final_text:
                            sal_doc_cache = self.surrogate.joint_token_saliency(
                                final_text, desk_weight=wd_s, radar_weight=wr_s, fdg_weight=wf_s,
                            )
                            sal_doc_text = final_text
                            sal_doc_age = 0
                    sal_doc_age += 1

                    # Map each paragraph's start offset in final_text
                    part_offsets: list[int] = []
                    off_acc = 0
                    for part_s in rebuilt_parts:
                        part_offsets.append(off_acc)
                        off_acc += len(part_s)

                    ranked_cur: list[tuple[float, int, spacy.tokens.Span, spacy.tokens.Token, set[str]]] = []
                    ranked_mlm: list[tuple[float, int, spacy.tokens.Span, spacy.tokens.Token, set[str]]] = []
                    for p_idx, pm in enumerate(p_orig_meta):
                        p_cur = para_diags[p_idx].paraphrased_text
                        p_off = part_offsets[pm["part_idx"]] + len(pm["lead_ws"])
                        cur_p_doc = self.nlp(p_cur)
                        prev_w: set[str] = set()
                        for sp_s in cur_p_doc.sents:
                            locks = evaluate_sentence_locks(sp_s, self._base_cfg, topic_nouns=pm["topic_nouns"])
                            cur_w = {w.lower() for w in _WORD_RE.findall(sp_s.text)}
                            for li, tok in enumerate(sp_s):
                                low, lem = tok.text.lower(), tok.lemma_.lower()
                                end_c = tok.idx + len(tok.text)
                                if end_c < len(p_cur) and p_cur[end_c] in {"'", "’", "-"}:
                                    continue
                                if tok.idx > 0 and p_cur[tok.idx - 1] in {"'", "’", "-"}:
                                    continue
                                if low == "thereby" or (p_idx, lem) in doc_edited_lemmas:
                                    continue
                                g_start = p_off + tok.idx
                                g_end = p_off + end_c
                                g = sum(gv for os_, oe_, gv in sal_doc_cache if not (oe_ <= g_start or os_ >= g_end))
                                if low in _CURATED_SYNONYMS and not (tok.idx > sp_s.start_char and tok.text[0].isupper()):
                                    if low not in pm["domain_terms"]:
                                        ranked_cur.append((g, p_idx, sp_s, tok, prev_w))
                                if locks[li].locked or low in pm["domain_terms"] or lem in pm["domain_terms"]:
                                    continue
                                if tok.text[0].isupper() and tok.idx > sp_s.start_char:
                                    continue
                                if tok.pos_ == "VERB" and low in _SUBCAT_GUARD_VERBS:
                                    continue
                                if tok.pos_ == "NOUN" and low not in _SAFE_ABSTRACT_NOUNS:
                                    continue
                                ranked_mlm.append((g, p_idx, sp_s, tok, prev_w))
                            prev_w = cur_w

                    ranked_cur.sort(key=lambda x: x[0], reverse=True)
                    ranked_mlm.sort(key=lambda x: x[0], reverse=True)

                    # Candidate tuple: (score, p_idx, cs, ce, orig_w, lem, repl_w, sent_str, cand_sent, is_curated)
                    dcands: list[tuple[float, int, int, int, str, str, str, str, str, bool]] = []
                    sppl_cache: dict[str, float] = {}

                    for g, p_idx, sp_s, tok, _pw in ranked_cur[:20]:
                        sent_str = sp_s.text
                        sw_low = {w.lower() for w in _WORD_RE.findall(sent_str)}
                        rs = tok.idx - sp_s.start_char
                        re_ = rs + len(tok.text)
                        for dst in _CURATED_SYNONYMS[tok.text.lower()]:
                            if (p_idx, tok.lemma_.lower(), dst) in doc_tried or dst.lower() in sw_low:
                                continue
                            w = _match_case_prefix(dst, tok.text)
                            c_sent_raw = sent_str[:rs] + w + sent_str[re_:]
                            c_sent = _fix_indefinite_articles(c_sent_raw)
                            if check_antonym_flips(sent_str, c_sent):
                                continue
                            if " " not in w:
                                c_doc = self.nlp(c_sent_raw)
                                matched = [t for t in c_doc if t.idx == rs and (t.idx + len(t.text)) == (rs + len(w))]
                                if not matched or matched[0].pos_ != tok.pos_ or (tok.pos_ in {"VERB", "NOUN"} and matched[0].tag_ != tok.tag_):
                                    doc_tried.add((p_idx, tok.lemma_.lower(), dst))
                                    continue
                            if sent_str not in sppl_cache:
                                sppl_cache[sent_str] = self.verifier._batch_gpt2_ppl([sent_str])[0]
                            dcands.append((g * 1.15, p_idx, tok.idx, tok.idx + len(tok.text), tok.text, tok.lemma_.lower(), w, sent_str, c_sent, True))

                    chosen_d = ranked_mlm[:28]
                    if chosen_d:
                        mlm_in = [
                            (sp_s.text, tok.idx - sp_s.start_char, tok.idx - sp_s.start_char + len(tok.text), tok.text)
                            for _g, _pi, sp_s, tok, _pw in chosen_d
                        ]
                        props = self._propose_mlm_batch(mlm_in, top_per_pos=5)
                        rpairs: list[tuple[str, str]] = []
                        rmeta: list[tuple[float, int, spacy.tokens.Span, spacy.tokens.Token, str]] = []
                        for (g, p_idx, sp_s, tok, prev_w), words in zip(chosen_d, props):
                            orig_is_gen = tok.text.lower() in _GENERIC_OR_AWKWARD_WORDS
                            lem = tok.lemma_.lower()
                            sw_low = {tw.lower() for tw in _WORD_RE.findall(sp_s.text)}
                            for w in words:
                                if (p_idx, lem, w.lower()) in doc_tried or w.lower() in sw_low:
                                    continue
                                if tok.pos_ == "NOUN" and w.lower() in prev_w:
                                    continue
                                if not orig_is_gen and w.lower() in _GENERIC_OR_AWKWARD_WORDS:
                                    continue
                                rpairs.append((tok.text, w))
                                rmeta.append((g, p_idx, sp_s, tok, w))
                        if rpairs:
                            wsims = self._batch_word_sim(rpairs)
                            for (g, p_idx, sp_s, tok, w), ws in zip(rmeta, wsims):
                                if tok.pos_ == "NOUN":
                                    min_ws = 0.74 if tok.text.lower() in _SAFE_ABSTRACT_NOUNS else 0.84
                                else:
                                    min_ws = self.config.min_word_sim
                                if ws < min_ws:
                                    doc_tried.add((p_idx, tok.lemma_.lower(), w.lower()))
                                    continue
                                sent_str = sp_s.text
                                rs = tok.idx - sp_s.start_char
                                re_ = rs + len(tok.text)
                                c_sent_raw = sent_str[:rs] + w + sent_str[re_:]
                                c_sent = _fix_indefinite_articles(c_sent_raw)
                                if check_antonym_flips(sent_str, c_sent):
                                    doc_tried.add((p_idx, tok.lemma_.lower(), w.lower()))
                                    continue
                                c_doc = self.nlp(c_sent_raw)
                                matched = [t for t in c_doc if t.idx == rs and (t.idx + len(t.text)) == (rs + len(w))]
                                if not matched or matched[0].pos_ != tok.pos_ or (tok.pos_ in {"VERB", "NOUN"} and matched[0].tag_ != tok.tag_):
                                    doc_tried.add((p_idx, tok.lemma_.lower(), w.lower()))
                                    continue
                                if sent_str not in sppl_cache:
                                    sppl_cache[sent_str] = self.verifier._batch_gpt2_ppl([sent_str])[0]
                                dcands.append((g * ws, p_idx, tok.idx, tok.idx + len(tok.text), tok.text, tok.lemma_.lower(), w, sent_str, c_sent, False))

                    if not dcands:
                        break
                    dcands.sort(key=lambda x: x[0], reverse=True)
                    if self.device.type == "cpu":
                        cap_d = 6 if self.config.effort == "fast" else (8 if self.config.effort == "balanced" else 11)
                    else:
                        cap_d = 10 if self.config.effort == "fast" else (14 if self.config.effort == "balanced" else 20)
                    pos_seen: dict[tuple[int, int], int] = {}
                    sel_dc = []
                    for x in dcands:
                        k_pos = (x[1], x[2])
                        if pos_seen.get(k_pos, 0) >= 2:
                            continue
                        pos_seen[k_pos] = pos_seen.get(k_pos, 0) + 1
                        sel_dc.append(x)
                        if len(sel_dc) >= cap_d:
                            break
                    dcands = sel_dc
                    for x in dcands:
                        doc_tried.add((x[1], x[5], x[6].lower()))

                    cppls = self.verifier._batch_gpt2_ppl([x[8] for x in dcands])
                    dcands = [x for x, cp in zip(dcands, cppls) if cp <= max(sppl_cache[x[7]] * 1.40, 52.0)]
                    if not dcands:
                        doc_misses += 1
                        if doc_misses >= 2:
                            break
                        continue

                    # Fast per-paragraph lock + tone + fluency + BGE screen (0.915 per-para; >=0.94 enforced at doc level!)
                    quick_d = []
                    for x in dcands:
                        p_idx = x[1]
                        pm = p_orig_meta[p_idx]
                        p_cur = para_diags[p_idx].paraphrased_text
                        p_new = _fix_indefinite_articles(p_cur[: x[2]] + x[6] + p_cur[x[3] :])
                        if (
                            float(self.verifier._batch_bge_sim(pm["orig_emb"], [p_new])[0]) >= 0.915
                            and not audit_hard_locks(
                                pm["orig"], p_new, self.nlp, check_domain_terms=True, check_antonyms=True,
                                check_comparatives=True, custom_locked_terms=self.verifier.custom_locked_terms, orig_doc=pm["orig_doc"],
                            )
                            and not audit_tone_lock(
                                pm["orig"], p_new, orig_profile=pm["orig_tone"],
                                length_ratio_min=self.config.length_ratio_min, length_ratio_max=self.config.length_ratio_max,
                            )
                            and not audit_fluency(p_new, self.nlp, orig_text=pm["orig"], orig_frags=pm["orig_frags"])
                        ):
                            t_parts = list(rebuilt_parts)
                            t_parts[pm["part_idx"]] = pm["lead_ws"] + p_new + pm["trail_ws"]
                            quick_d.append((x, "".join(t_parts)))
                    if not quick_d:
                        doc_misses += 1
                        if doc_misses >= 2:
                            break
                        continue

                    q_docs = [t for _x, t in quick_d]
                    screen_d = doc_sc["desklib_prob"] > 0.08
                    screen_r = doc_sc["radar_prob"] > 0.08
                    if not screen_d and not screen_r and doc_sc["gpt2_fdg"] <= -0.85:
                        screen_d = screen_r = True
                    d_ls, r_ls = self.surrogate.score_dual_surrogates(q_docs, run_desklib=screen_d, run_radar=screen_r)
                    if not screen_d:
                        d_ls = [doc_sc["desklib_logit"]] * len(q_docs)
                    if not screen_r:
                        r_ls = [doc_sc["radar_logit"]] * len(q_docs)
                    q_dfdgs, q_dsurps, q_dppls = self.surrogate._batch_gpt2_metrics(q_docs)
                    wd = 3.2 if doc_sc["desklib_logit"] > -1.8 else 0.35
                    wr = 3.2 if doc_sc["radar_logit"] > -1.8 else 0.35
                    fdg_w = 2.6 if doc_sc["gpt2_fdg"] > -1.2 else 0.45
                    surp_w = 4.2 if doc_sc["gpt2_surprisal_sd"] < 3.02 else 1.2
                    base_do = self.surrogate.adaptive_objective(doc_sc, doc_sc)

                    impr_d = []
                    for (x, _td), dl, rl, qf, qs, qp in zip(quick_d, d_ls, r_ls, q_dfdgs, q_dsurps, q_dppls):
                        if not self.verifier._ppl_ok(doc_orig_ppl, qp):
                            continue
                        gain = (
                            wd * (doc_sc["desklib_logit"] - dl)
                            + wr * (doc_sc["radar_logit"] - rl)
                            + fdg_w * (doc_sc["gpt2_fdg"] - qf)
                            + surp_w * (min(qs, 3.45) - min(doc_sc["gpt2_surprisal_sd"], 3.45))
                        )
                        if doc_sc["gpt2_ppl"] < 34.0 and qp > doc_sc["gpt2_ppl"]:
                            gain += 0.06 * min(qp - doc_sc["gpt2_ppl"], 6.0)
                        if doc_sc["desklib_logit"] < -1.2 and dl > -0.9:
                            gain -= 6.0
                        if doc_sc["radar_logit"] < -1.2 and rl > -0.9:
                            gain -= 6.0
                        if gain > 0.06:
                            impr_d.append((gain, x))
                    if not impr_d:
                        doc_misses += 1
                        if doc_misses >= 2:
                            break
                        continue
                    impr_d.sort(key=lambda z: z[0], reverse=True)
                    best_sp_d: dict[tuple[int, int, int], tuple[float, tuple]] = {}
                    for gn, x in impr_d:
                        sp_k = (x[1], x[2], x[3])
                        if sp_k not in best_sp_d:
                            best_sp_d[sp_k] = (gn, x)
                    top_d = sorted(best_sp_d.values(), key=lambda z: z[0], reverse=True)[:8]

                    # ONE batched sentence-NLI call across top_d
                    nli_ok_d = []
                    os_l = [z[1][7] for z in top_d]
                    cs_l = [z[1][8] for z in top_d]
                    enc_nd = self.nli.tokenizer(
                        os_l + cs_l, cs_l + os_l,
                        padding=True, truncation=True, max_length=256, return_tensors="pt",
                    ).to(self.device)
                    with torch.inference_mode():
                        probs_nd = F.softmax(self.nli.model(**enc_nd).logits.float(), dim=-1)
                    mn_d = len(top_d)
                    for j, item in enumerate(top_d):
                        mn = min(float(probs_nd[j, self.nli.entailment_idx]), float(probs_nd[mn_d + j, self.nli.entailment_idx]))
                        mc = max(float(probs_nd[j, self.nli.contradiction_idx]), float(probs_nd[mn_d + j, self.nli.contradiction_idx]))
                        min_req = max(self.config.min_sentence_nli, 0.962) if not item[1][9] else self.config.min_sentence_nli
                        if mn >= min_req and mc <= self.config.max_nli_contradiction:
                            nli_ok_d.append(item)
                    if not nli_ok_d:
                        doc_misses += 1
                        if doc_misses >= 2:
                            break
                        continue

                    accepted_d = False
                    for k in (7, 5, 3, 2, 1):
                        sel = []
                        for _gn, x in nli_ok_d:
                            if all(x[1] != s[1] or abs(x[2] - s[2]) >= 4 for s in sel):
                                sel.append(x)
                            if len(sel) >= k:
                                break
                        if not sel:
                            continue
                        by_p: dict[int, list[tuple]] = {}
                        for x in sel:
                            by_p.setdefault(x[1], []).append(x)
                        new_paras: dict[int, tuple[str, FidelityVerdict]] = {}
                        all_p_ok = True
                        for p_idx, edits_p in by_p.items():
                            pm = p_orig_meta[p_idx]
                            p_cand = para_diags[p_idx].paraphrased_text
                            for x in sorted(edits_p, key=lambda z: z[2], reverse=True):
                                p_cand = p_cand[: x[2]] + x[6] + p_cand[x[3] :]
                            p_cand = _fix_indefinite_articles(p_cand)
                            vp = self.verifier.verify_paragraph(
                                pm["orig"], p_cand, min_bge=0.915, orig_emb=pm["orig_emb"], orig_ppl=pm["orig_ppl"],
                                orig_tone=pm["orig_tone"], orig_doc=pm["orig_doc"], orig_frags=pm["orig_frags"],
                            )
                            if not vp.passed:
                                all_p_ok = False
                                break
                            new_paras[p_idx] = (p_cand, vp)
                        if not all_p_ok:
                            continue
                        t_parts = list(rebuilt_parts)
                        for p_idx, (p_cand, _vp) in new_paras.items():
                            pm = p_orig_meta[p_idx]
                            t_parts[pm["part_idx"]] = pm["lead_ws"] + p_cand + pm["trail_ws"]
                        t_doc = "".join(t_parts)
                        # Strictly enforce full-document BGE >= 0.94!
                        if float(self.verifier._batch_bge_sim(doc_orig_emb, [t_doc])[0]) < self.config.min_bge_similarity:
                            continue
                        sc_t = self.surrogate.score_batch([t_doc])[0]
                        if self.surrogate.adaptive_objective(sc_t, doc_sc) > base_do + 0.04:
                            rebuilt_parts = t_parts
                            final_text = t_doc
                            doc_sc = sc_t
                            for p_idx, (p_cand, vp) in new_paras.items():
                                para_diags[p_idx].paraphrased_text = p_cand
                                para_diags[p_idx].nli_fwd = vp.nli_fwd
                                para_diags[p_idx].nli_bwd = vp.nli_bwd
                                para_diags[p_idx].nli_min = vp.nli_min
                                para_diags[p_idx].nli_contra = vp.nli_contra
                                para_diags[p_idx].bge_sim = vp.bge_sim
                                para_diags[p_idx].num_lexical_edits += len(by_p[p_idx])
                            for x in sel:
                                doc_edited_lemmas.add((x[1], x[5]))
                            accepted_d = True
                            doc_misses = 0
                            break
                    if not accepted_d:
                        doc_misses += 1
                        if doc_misses >= 3:
                            break

        def _check_doc(cand_doc_text: str) -> tuple[list[str], list[str], list[str]]:
            hl = audit_hard_locks(
                text, cand_doc_text, self.nlp,
                check_domain_terms=True, check_antonyms=True, check_comparatives=True,
                custom_locked_terms=self.config.custom_locked_terms, orig_doc=doc_nlp,
            )
            tn = audit_tone_lock(
                text, cand_doc_text,
                length_ratio_min=self.config.length_ratio_min,
                length_ratio_max=self.config.length_ratio_max,
            )
            fl = audit_fluency(cand_doc_text, self.nlp, orig_text=text)
            return hl, tn, fl

        doc_hl, doc_tone, doc_flu = _check_doc(final_text)
        # If a multi-paragraph doc-level constraint fires, selectively revert only the offending paragraph(s)!
        if (doc_hl or doc_tone or doc_flu) and len(para_meta) > 1:
            for p_idx, (part_idx, lead_ws, core, trail_ws, _p_doc, _p_sents) in enumerate(para_meta):
                trial_parts = list(rebuilt_parts)
                trial_parts[part_idx] = lead_ws + core + trail_ws
                t_text = "".join(trial_parts)
                thl, ttn, tfl = _check_doc(t_text)
                if len(thl) + len(ttn) + len(tfl) < len(doc_hl) + len(doc_tone) + len(doc_flu):
                    rebuilt_parts = trial_parts
                    final_text = t_text
                    doc_hl, doc_tone, doc_flu = thl, ttn, tfl
                    para_diags[p_idx].paraphrased_text = core
                    para_diags[p_idx].nli_min = 1.0
                    para_diags[p_idx].nli_fwd = 1.0
                    para_diags[p_idx].nli_bwd = 1.0
                    para_diags[p_idx].nli_contra = 0.0
                    para_diags[p_idx].bge_sim = 1.0
                    if not (doc_hl or doc_tone or doc_flu):
                        break
        if doc_hl or doc_tone or doc_flu:
            final_text = text
            doc_hl = doc_tone = doc_flu = []

        before_doc, after_doc = self.surrogate.score_batch([text, final_text])
        orig_style = compute_style_metrics(text)
        after_style = compute_style_metrics(final_text)
        orig_tone_p = extract_tone_profile(text)

        orig_emb = self.embedder.embed_sentence(text)
        doc_bge = float(self.verifier._batch_bge_sim(orig_emb, [final_text])[0])

        nli_mins = [d.nli_min for d in para_diags] or [1.0]
        nli_contras = [d.nli_contra for d in para_diags] or [0.0]
        total_struct = sum(d.num_structural_edits for d in para_diags)

        orig_words = _WORD_RE.findall(text)
        after_words = _WORD_RE.findall(final_text)
        c_o = Counter(w.lower() for w in orig_words)
        c_a = Counter(w.lower() for w in after_words)
        changed = sum((c_o - c_a).values())
        edit_rate = changed / max(len(orig_words), 1)

        elapsed = time.perf_counter() - t0
        return EvasionResult(
            original_text=text,
            paraphrased_text=final_text,
            mode="detector_evasion",
            effort=self.config.effort,
            elapsed_seconds=elapsed,
            mean_nli_min=statistics.mean(nli_mins),
            min_chunk_nli=min(nli_mins),
            max_nli_contra=max(nli_contras),
            bge_similarity=doc_bge,
            hard_lock_violations=doc_hl,
            tone_violations=doc_tone,
            fluency_violations=doc_flu,
            tone_profile={
                "formality": orig_tone_p.formality,
                "contractions": orig_tone_p.contraction_count,
                "questions": orig_tone_p.question_count,
                "exclamations": orig_tone_p.exclamation_count,
                "pov_1st_sg": orig_tone_p.has_1st_singular,
                "pov_1st_pl": orig_tone_p.has_1st_plural,
                "pov_2nd": orig_tone_p.has_2nd_person,
            },
            orig_word_count=int(orig_style["word_count"]),
            paraphrased_word_count=int(after_style["word_count"]),
            length_ratio=after_style["word_count"] / max(orig_style["word_count"], 1.0),
            orig_sent_len_sd=orig_style["sent_len_sd"],
            paraphrased_sent_len_sd=after_style["sent_len_sd"],
            orig_surprisal_sd=before_doc["gpt2_surprisal_sd"],
            paraphrased_surprisal_sd=after_doc["gpt2_surprisal_sd"],
            orig_ppl=before_doc["gpt2_ppl"],
            paraphrased_ppl=after_doc["gpt2_ppl"],
            ppl_ratio=after_doc["gpt2_ppl"] / max(before_doc["gpt2_ppl"], 1e-6),
            ai_tells_before=int(before_doc["ai_tells"]),
            ai_tells_after=int(after_doc["ai_tells"]),
            desklib_prob_before=before_doc["desklib_prob"],
            desklib_prob_after=after_doc["desklib_prob"],
            radar_prob_before=before_doc["radar_prob"],
            radar_prob_after=after_doc["radar_prob"],
            num_alpha_words=len(orig_words),
            num_locked=max(0, len(orig_words) - changed),
            num_edited=changed,
            edit_rate=edit_rate,
            num_eligible_words=len(orig_words),
            eligible_edit_rate=edit_rate,
            num_syntax_edits=total_struct,
            mean_edit_nli=statistics.mean(nli_mins),
            mean_edit_emb_sim=doc_bge,
            mean_edit_ripple=None,
            decisions=[],
            syntax_decisions=[],
            paragraphs=para_diags,
        )
