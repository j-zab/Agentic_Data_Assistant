import re
from collections.abc import Iterable
from typing import Any


# ---------------------------------------------------------------------
# SCORING CONFIGURATION
# ---------------------------------------------------------------------

RELEVANCE_WEIGHTS = {
    "mosquito_vector": 0.30,
    "pathogen_symbiont": 0.25,
    "detection_methodology": 0.20,
    "tissue_transmission": 0.15,
    "document_topic_overlap": 0.10,
}

# Weights used when the uploaded document is not primarily about
# mosquito/vector biology.
GENERAL_RELEVANCE_WEIGHTS = {
    "organism_or_subject": 0.25,
    "pathogen_or_research_target": 0.25,
    "detection_methodology": 0.20,
    "biological_process": 0.15,
    "document_topic_overlap": 0.15,
}

TITLE_WEIGHT = 0.65
ABSTRACT_WEIGHT = 0.35

# A modest penalty is applied only when the uploaded document is
# mosquito/vector-focused and a publication has no mosquito/vector evidence.
MOSQUITO_DOMAIN_PENALTY = 0.80

HIGH_RELEVANCE_THRESHOLD = 0.65
MODERATE_RELEVANCE_THRESHOLD = 0.35


# ---------------------------------------------------------------------
# CONCEPT DEFINITIONS
# ---------------------------------------------------------------------

# Specific concepts are listed before broader concepts.
# Matching logic below prevents a specific match from being counted again
# as a broader concept when the same text span is responsible for both.

CONCEPT_PATTERNS = {
    "mosquito_vector": {
        "anopheles": [
            r"\banopheles\b",
        ],
        "aedes": [
            r"\baedes\b",
        ],
        "culex": [
            r"\bculex\b",
        ],
        "mosquito_larvae": [
            r"\bmosquito(?:es)?\s+larvae\b",
            r"\blarval\s+mosquito(?:es)?\b",
            r"\bmosquito\s+larvae\b",
        ],
        "mosquito": [
            r"\bmosquito(?:es)?\b",
        ],
        "culicidae": [
            r"\bculicidae\b",
        ],
        "vector_biology": [
            r"\bbiological\s+vector(?:s)?\b",
            r"\bvector\s+biology\b",
            r"\bvector\s+competence\b",
            r"\bvector\s+surveillance\b",
        ],
    },

    "pathogen_symbiont": {
        "microsporidia_mb": [
            r"\bmicrosporidia[\s-]+mb\b",
            r"\bmicrosporidium[\s-]+mb\b",
        ],
        "microsporidia": [
            r"\bmicrosporidia\b",
            r"\bmicrosporidium\b",
        ],
        "wolbachia": [
            r"\bwolbachia\b",
        ],
        "plasmodium": [
            r"\bplasmodium\b",
        ],
        "symbiont": [
            r"\bsymbiont(?:s|ic)?\b",
            r"\bendosymbiont(?:s)?\b",
        ],
        "parasite": [
            r"\bparasite(?:s|ic)?\b",
            r"\bparasitic\s+infection\b",
        ],
        "pathogen": [
            r"\bpathogen(?:s|ic)?\b",
        ],
        "infection": [
            r"\binfection(?:s)?\b",
            r"\binfected\b",
        ],
        "virus": [
            r"\bvirus(?:es)?\b",
            r"\bviral\b",
        ],
        "bacteria": [
            r"\bbacteri(?:a|al)\b",
        ],
        "fungi": [
            r"\bfung(?:us|i|al)\b",
        ],
        "protozoa": [
            r"\bprotozo(?:a|an)\b",
        ],
    },

    "detection_methodology": {
        "micro_ct": [
            r"\bmicro-?ct\b",
            r"\bcomputed\s+tomography\b",
        ],
        "metagenomics": [
            r"\bmetagenom(?:e|ic|ics)\b",
        ],
        "next_generation_sequencing": [
            r"\bnext[\s-]+generation\s+sequencing\b",
            r"\bngs\b",
        ],
        "sequencing": [
            r"\bsequenc(?:e|ing)\b",
        ],
        "qpcr": [
            r"\bq[\s-]?pcr\b",
            r"\breal[\s-]?time\s+pcr\b",
        ],
        "pcr": [
            r"\bpcr\b",
            r"\bpolymerase\s+chain\s+reaction\b",
        ],
        "microscopy": [
            r"\bmicroscop(?:y|ic|ical)\b",
        ],
        "molecular_detection": [
            r"\bmolecular\s+detection\b",
            r"\bmolecular\s+diagnos(?:is|tic)\b",
            r"\bnucleic\s+acid\s+detection\b",
        ],
        "machine_learning": [
            r"\bmachine\s+learning\b",
        ],
        "deep_learning": [
            r"\bdeep\s+learning\b",
        ],
        "neural_network": [
            r"\bneural\s+network(?:s)?\b",
            r"\bconvolutional\s+neural\s+network(?:s)?\b",
            r"\bcnn(?:s)?\b",
            r"\bgru\b",
            r"\blstm\b",
        ],
        "computer_vision": [
            r"\bcomputer\s+vision\b",
            r"\bimage\s+classification\b",
            r"\bvideo\s+classification\b",
            r"\bimage\s+analysis\b",
            r"\bvideo\s+analysis\b",
        ],
        "behavioural_analysis": [
            r"\bbehavio[u]?ral\s+analysis\b",
            r"\bmovement\s+analysis\b",
            r"\bmotion\s+analysis\b",
            r"\bactivity\s+analysis\b",
        ],
        "diagnostics": [
            r"\bdiagnostic(?:s|al)?\b",
            r"\bdetection\s+method(?:s|ology)?\b",
        ],
        "non_destructive_detection": [
            r"\bnon[\s-]?destructive\b",
            r"\bnon[\s-]?invasive\b",
        ],
    },

    "tissue_transmission": {
        "vertical_transmission": [
            r"\bvertical\s+transmission\b",
            r"\bmaternal\s+transmission\b",
            r"\btransovarial\s+transmission\b",
        ],
        "horizontal_transmission": [
            r"\bhorizontal\s+transmission\b",
        ],
        "reproductive_tissue": [
            r"\breproductive\s+tissue(?:s)?\b",
            r"\bovary\b",
            r"\bovaries\b",
            r"\btestes\b",
            r"\bgonad(?:s)?\b",
        ],
        "offspring": [
            r"\boffspring\b",
            r"\bprogeny\b",
        ],
        "life_stage": [
            r"\blife[\s-]?stage(?:s)?\b",
            r"\blarval\s+stage\b",
            r"\badult\s+mosquito(?:es)?\b",
        ],
        "tissue_distribution": [
            r"\btissue\s+distribution\b",
            r"\btissue\s+tropism\b",
            r"\borgan\s+distribution\b",
        ],
    },
}


GENERAL_CONCEPT_PATTERNS = {
    "organism_or_subject": {
        "plant": [
            r"\bplant(?:s)?\b",
            r"\bcrop(?:s)?\b",
            r"\bvegetation\b",
        ],
        "human": [
            r"\bhuman(?:s)?\b",
            r"\bpatient(?:s)?\b",
            r"\bclinical\s+population\b",
        ],
        "animal": [
            r"\banimal(?:s)?\b",
            r"\bmammal(?:s)?\b",
            r"\bvertebrate(?:s)?\b",
        ],
        "microorganism": [
            r"\bmicroorganism(?:s)?\b",
            r"\bmicrobe(?:s)?\b",
            r"\bmicrobial\b",
        ],
        "bacterium": [
            r"\bbacteri(?:a|al)\b",
        ],
        "fungus": [
            r"\bfung(?:us|i|al)\b",
        ],
        "virus": [
            r"\bvirus(?:es)?\b",
            r"\bviral\b",
        ],
        "parasite": [
            r"\bparasite(?:s|ic)?\b",
        ],
    },

    "pathogen_or_research_target": {
        "microsporidia": [
            r"\bmicrosporidia\b",
            r"\bmicrosporidium\b",
        ],
        "wolbachia": [
            r"\bwolbachia\b",
        ],
        "plasmodium": [
            r"\bplasmodium\b",
        ],
        "pathogen": [
            r"\bpathogen(?:s|ic)?\b",
        ],
        "infection": [
            r"\binfection(?:s)?\b",
            r"\binfected\b",
        ],
        "disease": [
            r"\bdisease(?:s)?\b",
        ],
        "parasite": [
            r"\bparasite(?:s|ic)?\b",
        ],
        "symbiont": [
            r"\bsymbiont(?:s|ic)?\b",
        ],
    },

    "detection_methodology": {
        # Reuse the same methodology patterns as the domain-specific scorer.
        **CONCEPT_PATTERNS["detection_methodology"],
    },

    "biological_process": {
        "transmission": [
            r"\btransmission\b",
            r"\btransmitted\b",
        ],
        "reproduction": [
            r"\breproduction\b",
            r"\breproductive\b",
        ],
        "development": [
            r"\bdevelopment(?:al)?\b",
            r"\bgrowth\b",
        ],
        "host_pathogen_interaction": [
            r"\bhost[\s-]?pathogen\s+interaction\b",
            r"\bhost[\s-]?microbe\s+interaction\b",
            r"\bhost\s+response\b",
        ],
        "prevalence": [
            r"\bprevalence\b",
            r"\bincidence\b",
        ],
        "epidemiology": [
            r"\bepidemiolog(?:y|ical)\b",
        ],
    },
}


# ---------------------------------------------------------------------
# BACKWARD-COMPATIBLE TERM LISTS
# ---------------------------------------------------------------------

def _flatten_patterns(pattern_group: dict) -> list[str]:
    return [
        pattern
        for patterns in pattern_group.values()
        for pattern in patterns
    ]


MOSQUITO_TERMS = _flatten_patterns(
    CONCEPT_PATTERNS["mosquito_vector"]
)

PATHOGEN_SYMBIONT_TERMS = _flatten_patterns(
    CONCEPT_PATTERNS["pathogen_symbiont"]
)

METHODOLOGY_TERMS = _flatten_patterns(
    CONCEPT_PATTERNS["detection_methodology"]
)

TISSUE_TRANSMISSION_TERMS = _flatten_patterns(
    CONCEPT_PATTERNS["tissue_transmission"]
)


# ---------------------------------------------------------------------
# TEXT NORMALIZATION
# ---------------------------------------------------------------------

def _clean(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, (list, tuple, set)):
        return " ".join(
            _clean(item)
            for item in value
            if item is not None
        )

    if isinstance(value, dict):
        return " ".join(
            _clean(item)
            for item in value.values()
            if item is not None
        )

    text = str(value)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def _as_text(value: Any) -> str:
    return _clean(value)


def _tokens(value: Any) -> set[str]:
    text = _clean(value).lower()

    return {
        token
        for token in re.findall(r"[a-z0-9]+", text)
        if len(token) > 1
    }


def _coverage(source: Any, target: Any) -> float:
    """
    Calculate the proportion of target tokens found in source.
    """
    source_tokens = _tokens(source)
    target_tokens = _tokens(target)

    if not source_tokens or not target_tokens:
        return 0.0

    return len(source_tokens & target_tokens) / len(target_tokens)


# ---------------------------------------------------------------------
# CONCEPT MATCHING
# ---------------------------------------------------------------------

def _matched_concepts(
    text: Any,
    concept_patterns: dict,
) -> dict[str, list[str]]:
    """
    Return matched concept names and evidence.

    More specific patterns are evaluated first. If a specific match
    overlaps a broader match, the broader match is not counted again.

    This prevents phrases such as "Microsporidia MB" from inflating
    both the specific and generic Microsporidia concept counts.
    """
    normalized = _clean(text).lower()

    results = {}
    occupied_spans = []

    for concept, patterns in concept_patterns.items():
        matches = []

        for pattern in patterns:
            for match in re.finditer(pattern, normalized, flags=re.IGNORECASE):
                start, end = match.span()

                overlaps = any(
                    start < occupied_end and end > occupied_start
                    for occupied_start, occupied_end in occupied_spans
                )

                if overlaps:
                    continue

                matches.append(match.group(0))
                occupied_spans.append((start, end))

        if matches:
            results[concept] = list(dict.fromkeys(matches))

    return results


def _concept_score(matches: dict[str, list[str]]) -> float:
    """
    Convert the number of distinct matched concepts into a bounded score.
    """
    count = len(matches)

    if count == 0:
        return 0.0

    if count == 1:
        return 0.50

    if count == 2:
        return 0.75

    return 1.0


def _term_score(text: Any, terms: list[str]) -> float:
    """
    Backward-compatible term-based scoring helper.
    """
    normalized = _clean(text).lower()

    if not normalized:
        return 0.0

    matches = sum(
        1
        for pattern in terms
        if re.search(pattern, normalized, flags=re.IGNORECASE)
    )

    if matches == 0:
        return 0.0

    return min(1.0, matches / 3.0)


def _category(score: float) -> str:
    if score >= HIGH_RELEVANCE_THRESHOLD:
        return "Highly Relevant"

    if score >= MODERATE_RELEVANCE_THRESHOLD:
        return "Moderately Relevant"

    return "Low Relevance"


# ---------------------------------------------------------------------
# DOCUMENT PROFILE
# ---------------------------------------------------------------------

def _field_text(document_analysis: Any, field: str) -> str:
    if not isinstance(document_analysis, dict):
        return ""

    return _clean(document_analysis.get(field))


def _document_profile(document_analysis: Any) -> dict:
    """
    Extract the uploaded document's research profile.
    """
    if not isinstance(document_analysis, dict):
        return {
            "text": "",
            "focused_text": "",
            "mosquito_focused": False,
            "main_topics": "",
            "key_findings": "",
        }

    main_topics = _field_text(document_analysis, "main_topics")
    key_findings = _field_text(document_analysis, "key_findings")
    methodology = _field_text(document_analysis, "methodology")
    important_data = _field_text(document_analysis, "important_data")
    overview = _field_text(document_analysis, "overview")

    focused_text = " ".join(
        part
        for part in (main_topics, key_findings)
        if part
    )

    full_text = " ".join(
        part
        for part in (
            main_topics,
            key_findings,
            methodology,
            important_data,
            overview,
        )
        if part
    )

    mosquito_matches = _matched_concepts(
        full_text,
        CONCEPT_PATTERNS["mosquito_vector"],
    )

    return {
        "text": full_text,
        "focused_text": focused_text or full_text,
        "mosquito_focused": bool(mosquito_matches),
        "main_topics": main_topics,
        "key_findings": key_findings,
    }


def _analysis_profile(document_analysis: Any) -> dict:
    """
    Retained as a compatibility helper.
    """
    profile = _document_profile(document_analysis)

    return {
        "text": profile["text"],
        "focused_text": profile["focused_text"],
        "mosquito_focused": profile["mosquito_focused"],
        "main_topics": profile["main_topics"],
        "key_findings": profile["key_findings"],
    }


# ---------------------------------------------------------------------
# PUBLICATION EVIDENCE
# ---------------------------------------------------------------------

def _publication_text(publication: dict) -> tuple[str, str]:
    title = _clean(
        publication.get("title")
        or publication.get("Title")
    )

    abstract = _clean(
        publication.get("abstract")
        or publication.get("Abstract")
    )

    return title, abstract


def _weighted_text_score(
    title_score: float,
    abstract_score: float,
    has_title: bool,
    has_abstract: bool,
) -> float:
    """
    Combine title and abstract scores.

    Missing fields do not count as negative evidence. Available evidence
    is reweighted to sum to one.
    """
    weighted_total = 0.0
    available_weight = 0.0

    if has_title:
        weighted_total += title_score * TITLE_WEIGHT
        available_weight += TITLE_WEIGHT

    if has_abstract:
        weighted_total += abstract_score * ABSTRACT_WEIGHT
        available_weight += ABSTRACT_WEIGHT

    if available_weight == 0:
        return 0.0

    return weighted_total / available_weight


def _dimension_score(
    title: str,
    abstract: str,
    patterns: dict,
) -> tuple[float, dict]:
    title_matches = _matched_concepts(title, patterns)
    abstract_matches = _matched_concepts(abstract, patterns)

    title_score = _concept_score(title_matches)
    abstract_score = _concept_score(abstract_matches)

    combined_score = _weighted_text_score(
        title_score,
        abstract_score,
        bool(title),
        bool(abstract),
    )

    return combined_score, {
        "title_score": round(title_score, 4),
        "abstract_score": round(abstract_score, 4),
        "combined_score": round(combined_score, 4),
        "title_matches": title_matches,
        "abstract_matches": abstract_matches,
    }


def _document_overlap_score(
    publication_text: str,
    document_profile: dict,
    query: Any = None,
) -> tuple[float, dict]:
    """
    Compare a publication against focused document topics and search query.

    Main topics and key findings are preferred over the entire document
    analysis so long methodology/overview fields do not dilute the score.
    """
    focused_text = document_profile.get("focused_text", "")
    query_text = _clean(query)

    document_score = _coverage(publication_text, focused_text)
    query_score = _coverage(publication_text, query_text)

    if query_score > 0 and document_score > 0:
        combined = (0.60 * document_score) + (0.40 * query_score)
    elif query_score > 0:
        combined = query_score
    else:
        combined = document_score

    return min(1.0, combined), {
        "document_topic_overlap": round(document_score, 4),
        "query_overlap": round(query_score, 4),
    }


# ---------------------------------------------------------------------
# MAIN RANKING FUNCTION
# ---------------------------------------------------------------------

def rank_publications(
    publications: list,
    document_analysis: dict = None,
    query: str = None,
) -> list:
    """
    Rank publications by their relevance to the uploaded document
    and/or academic search query.

    Public interface preserved:
        rank_publications(publications, document_analysis=None, query=None)

    The returned relevance_score is a heuristic ranking score,
    not a statistical probability.
    """
    if not isinstance(publications, list):
        return []

    profile = _document_profile(document_analysis)
    mosquito_focused = profile["mosquito_focused"]

    ranked = []

    for original_publication in publications:
        if not isinstance(original_publication, dict):
            continue

        publication = dict(original_publication)

        title, abstract = _publication_text(publication)
        combined_text = " ".join(
            part for part in (title, abstract) if part
        )

        # -------------------------------------------------------------
        # Choose scoring mode
        # -------------------------------------------------------------

        if mosquito_focused:
            weights = RELEVANCE_WEIGHTS
            scoring_mode = "mosquito_vector"

            mosquito_score, mosquito_details = _dimension_score(
                title,
                abstract,
                CONCEPT_PATTERNS["mosquito_vector"],
            )

            pathogen_score, pathogen_details = _dimension_score(
                title,
                abstract,
                CONCEPT_PATTERNS["pathogen_symbiont"],
            )

            methodology_score, methodology_details = _dimension_score(
                title,
                abstract,
                CONCEPT_PATTERNS["detection_methodology"],
            )

            tissue_score, tissue_details = _dimension_score(
                title,
                abstract,
                CONCEPT_PATTERNS["tissue_transmission"],
            )

            overlap_score, overlap_details = _document_overlap_score(
                combined_text,
                profile,
                query,
            )

            breakdown = {
                "mosquito_vector": mosquito_score,
                "pathogen_symbiont": pathogen_score,
                "detection_methodology": methodology_score,
                "tissue_transmission": tissue_score,
                "document_topic_overlap": overlap_score,
            }

            dimension_details = {
                "mosquito_vector": mosquito_details,
                "pathogen_symbiont": pathogen_details,
                "detection_methodology": methodology_details,
                "tissue_transmission": tissue_details,
                **overlap_details,
            }

        else:
            weights = GENERAL_RELEVANCE_WEIGHTS
            scoring_mode = "general_scientific"

            subject_score, subject_details = _dimension_score(
                title,
                abstract,
                GENERAL_CONCEPT_PATTERNS["organism_or_subject"],
            )

            target_score, target_details = _dimension_score(
                title,
                abstract,
                GENERAL_CONCEPT_PATTERNS["pathogen_or_research_target"],
            )

            methodology_score, methodology_details = _dimension_score(
                title,
                abstract,
                GENERAL_CONCEPT_PATTERNS["detection_methodology"],
            )

            process_score, process_details = _dimension_score(
                title,
                abstract,
                GENERAL_CONCEPT_PATTERNS["biological_process"],
            )

            overlap_score, overlap_details = _document_overlap_score(
                combined_text,
                profile,
                query,
            )

            breakdown = {
                "organism_or_subject": subject_score,
                "pathogen_or_research_target": target_score,
                "detection_methodology": methodology_score,
                "biological_process": process_score,
                "document_topic_overlap": overlap_score,
            }

            dimension_details = {
                "organism_or_subject": subject_details,
                "pathogen_or_research_target": target_details,
                "detection_methodology": methodology_details,
                "biological_process": process_details,
                **overlap_details,
            }

        # -------------------------------------------------------------
        # Weighted score
        # -------------------------------------------------------------

        raw_score = sum(
            breakdown[dimension] * weight
            for dimension, weight in weights.items()
        )

        raw_score = max(0.0, min(1.0, raw_score))

        # -------------------------------------------------------------
        # Domain-aware adjustment
        # -------------------------------------------------------------

        domain_penalty_applied = False
        domain_penalty_reason = None

        final_score = raw_score

        if mosquito_focused:
            if breakdown.get("mosquito_vector", 0.0) == 0.0:
                final_score *= MOSQUITO_DOMAIN_PENALTY
                domain_penalty_applied = True
                domain_penalty_reason = (
                    "The uploaded document is mosquito/vector-focused, "
                    "but this publication contains no detected "
                    "mosquito/vector evidence."
                )

        final_score = max(0.0, min(1.0, final_score))

        # -------------------------------------------------------------
        # Evidence confidence
        # -------------------------------------------------------------

        has_title = bool(title)
        has_abstract = bool(abstract)

        if has_title and has_abstract:
            evidence_confidence = "high"
        elif has_title or has_abstract:
            evidence_confidence = "moderate"
        else:
            evidence_confidence = "low"

        # -------------------------------------------------------------
        # Store stable output fields
        # -------------------------------------------------------------

        publication["relevance_score"] = round(final_score, 4)
        publication["relevance_percentage"] = round(
            final_score * 100,
            2,
        )
        publication["relevance_category"] = _category(final_score)

        publication["relevance_breakdown"] = {
            key: round(value, 4)
            for key, value in breakdown.items()
        }

        publication["relevance_weighted_breakdown"] = {
            key: round(
                breakdown[key] * weights[key],
                4,
            )
            for key in weights
        }

        publication["relevance_diagnostics"] = {
            "scoring_mode": scoring_mode,
            "raw_score": round(raw_score, 4),
            "final_score": round(final_score, 4),
            "domain_penalty_applied": domain_penalty_applied,
            "domain_penalty_reason": domain_penalty_reason,
            "mosquito_focused_document": mosquito_focused,
            "has_title": has_title,
            "has_abstract": has_abstract,
            "evidence_confidence": evidence_confidence,
            "dimension_details": dimension_details,
            "score_interpretation": (
                "Heuristic relevance ranking score; not a probability."
            ),
        }

        ranked.append(publication)

    # -------------------------------------------------------------
    # Sort highest relevance first
    # -------------------------------------------------------------

    ranked.sort(
        key=lambda item: (
            item.get("relevance_score", 0.0),
            bool(_clean(item.get("abstract"))),
            bool(_clean(item.get("doi"))),
        ),
        reverse=True,
    )

    return ranked


def score_publications(
    publications: list,
    document_analysis: dict = None,
    query: str = None,
) -> list:
    """
    Backward-compatible wrapper for publication ranking.
    """
    return rank_publications(
        publications=publications,
        document_analysis=document_analysis,
        query=query,
    )