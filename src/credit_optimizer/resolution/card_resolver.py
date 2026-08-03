import re
from typing import Optional, Dict, List, Set
from dataclasses import dataclass


def _split_compound(word: str) -> str:
    """
    Try to insert spaces into a compound word using a known-words dictionary.

    "travelone"  → "travel one"
    "simplycash" → "simply cash"
    "platinumtravel" → "platinum travel"

    Uses a greedy longest-first match against a small credit-card vocabulary.
    Returns the original word unchanged if no split is found.
    """
    # NOTE: compound words like "travelone" must NOT be in _VOCAB so the greedy
    # split breaks them into components ("travel" + "one").  Only include the
    # component words here.
    _VOCAB = sorted([
        "platinum", "travel", "infinia", "regalia", "millennia",
        "diners", "atlas", "simply", "cash", "elite", "amazon",
        "flipkart", "swiggy", "zomato", "gold", "silver", "rewards", "miles",
        "one", "plus", "prime", "select", "signature", "world",
    ], key=len, reverse=True)  # longest first so "platinum" beats "plat"

    result: list[str] = []
    remaining = word.lower()
    while remaining:
        matched = False
        for w in _VOCAB:
            if remaining.startswith(w):
                result.append(w)
                remaining = remaining[len(w):]
                matched = True
                break
        if not matched:
            # No known-word match — absorb one char and keep going
            if result:
                result[-1] += remaining[0]
            else:
                result.append(remaining[0])
            remaining = remaining[1:]
    split = " ".join(result).strip()
    return split if split != word else word


# Words that appear inside card-name aliases but carry no card-identification
# signal on their own.  Used by extract_from_text Pass 2 to skip obvious
# non-card tokens during per-word resolve().  Keep this list small — only add
# a word if it demonstrably causes false positives in practice.
_ALIAS_STOP_WORDS: Set[str] = {
    "for", "the", "and", "with", "is", "am", "are",
    "my", "i", "a", "an", "of", "to", "in", "about",
}


@dataclass
class CardAliasIndex:
    """Immutable alias-to-card_id lookup built from registry manifests."""

    _alias_map: Dict[str, str]  # normalized alias -> canonical card_id

    @classmethod
    def from_registry(cls, registry_store) -> "CardAliasIndex":
        """
        Build index from all card manifests in the registry.

        Tries get_all_cards() (RegistryStore API) then get_all_card_manifests()
        for forward-compat.  Falls back to an empty index on any error.
        """
        aliases: Dict[str, str] = {}

        try:
            if hasattr(registry_store, 'get_all_cards'):
                manifests = registry_store.get_all_cards(active_only=False)
            else:
                manifests = registry_store.get_all_card_manifests()
        except Exception:
            manifests = []

        for manifest in manifests:
            card_id = manifest.card_id
            card_name = getattr(manifest, 'card_name', '') or card_id

            # Generate all plausible aliases
            generated: Set[str] = set()

            # From card_id (slug form)
            generated.add(card_id)                                    # hsbc_travelone
            generated.add(card_id.replace("_", ""))                     # hsbctravelone
            generated.add(card_id.replace("_", " "))                    # hsbc travelone

            # From card_name (display form)
            name_lower = card_name.lower().strip()
            generated.add(name_lower)                                 # hsbc travelone credit card
            generated.add(name_lower.replace(" ", ""))                # hsbctravelonecreditcard
            generated.add(name_lower.replace("-", " "))               # hsbc travelone credit card

            # Remove common suffixes
            for suffix in [" credit card", " card", " credit"]:
                if name_lower.endswith(suffix):
                    short = name_lower[:-len(suffix)].strip()
                    generated.add(short)                              # hsbc travelone
                    generated.add(short.replace(" ", ""))             # hsbctravelone

            # Short name without issuer prefix (the critical fix!)
            words = name_lower.split()

            # Determine how many leading words form the issuer name.
            # Known multi-word issuers must be listed here so that the product
            # name is derived by dropping all issuer words, not just the first.
            # e.g. "American Express Platinum Travel" → issuer_len=2 → "Platinum Travel"
            _MULTI_WORD_ISSUERS: list[tuple[str, ...]] = [
                ("american", "express"),
            ]
            issuer_len = 1  # default: single-word issuer
            for prefix in _MULTI_WORD_ISSUERS:
                if words[:len(prefix)] == list(prefix):
                    issuer_len = len(prefix)
                    break

            if len(words) > issuer_len:
                no_issuer = " ".join(words[issuer_len:])
                generated.add(no_issuer)                              # travelone credit card
                generated.add(no_issuer.replace(" ", ""))             # travelonecreditcard

                # Remove suffix from no-issuer version too
                for suffix in [" credit card", " card", " credit"]:
                    if no_issuer.endswith(suffix):
                        generated.add(no_issuer[:-len(suffix)].strip())  # travelone

            # Add issuer + product-name combinations, including split compound forms.
            # e.g. "hsbc travelone" → also add "hsbc travel one", "travel one"
            if len(words) > issuer_len:
                issuer = " ".join(words[:issuer_len])
                short_no_suffix = words[issuer_len]
                split_product = _split_compound(short_no_suffix)

                generated.add(f"{issuer} {short_no_suffix}")    # amex platinum / hsbc travelone
                generated.add(f"{issuer} {split_product}")      # amex platinum  / hsbc travel one
                generated.add(short_no_suffix)                   # platinum / travelone
                generated.add(split_product)                     # platinum / travel one

            # Store all aliases
            for alias in generated:
                normalized = cls._normalize(alias)
                if normalized and len(normalized) >= 3:  # Ignore trivial matches
                    aliases[normalized] = card_id

        return cls(aliases)

    @classmethod
    def from_card_ids(cls, card_ids: List[str]) -> "CardAliasIndex":
        """
        Build index from a plain list of card_id strings (e.g. from the vector store).

        Used when the registry is empty or unavailable — the card_ids themselves
        are used as both the alias and the canonical slug, with common variant
        forms generated automatically.
        """
        class _Manifest:
            def __init__(self, cid: str) -> None:
                self.card_id = cid
                self.card_name = cid.replace("_", " ").title()

        fake_store = type("_FakeStore", (), {
            "get_all_cards": lambda self, **kw: [_Manifest(c) for c in card_ids],
        })()
        return cls.from_registry(fake_store)

    @staticmethod
    def _normalize(text: str) -> str:
        """Normalize for matching: lowercase, remove extra spaces, keep alphanumeric."""
        text = text.lower().strip()
        text = re.sub(r'\s+', ' ', text)
        return text

    def resolve(self, query: str) -> Optional[str]:
        """Resolve a user-typed card name to canonical card_id."""
        normalized = self._normalize(query)
        if not normalized:
            return None

        # 1. Exact match
        if normalized in self._alias_map:
            return self._alias_map[normalized]

        # 2. Remove common suffixes and retry
        for suffix in [" credit card", " card", " credit"]:
            if normalized.endswith(suffix):
                retry = normalized[:-len(suffix)].strip()
                if retry in self._alias_map:
                    return self._alias_map[retry]

        # 3. Substring match — direction: alias is a substring of the query.
        # The user typed a longer phrase that contains a known alias verbatim,
        # e.g. "tell me about hsbc travel one please".
        # Only spaced aliases are used; concatenated no-space keys like
        # "americanexpressplatinumtravelcreditcard" would false-positive against
        # short tokens like "credit" or "card" that happen to be substrings.
        # The reverse direction (query inside alias) is intentionally omitted:
        # it causes false positives for any short word that appears inside a
        # long multi-word alias.  Word-overlap in step 4 covers prefix queries
        # like "amex platinum" → "amex platinum travel" cleanly.
        for alias, card_id in self._alias_map.items():
            if " " in alias and alias in normalized:
                return card_id

        # 4. Word overlap scoring for fuzzy match.
        query_words = set(normalized.split())
        scores: dict[str, int] = {}  # card_id → best overlap across all its aliases

        for alias, card_id in self._alias_map.items():
            alias_words = set(alias.split())
            overlap = len(query_words & alias_words)
            if overlap > scores.get(card_id, 0):
                scores[card_id] = overlap

        if not scores:
            return None

        best_card = max(scores, key=lambda c: scores[c])
        best_score = scores[best_card]

        if len(query_words) == 1:
            # Single-word query (e.g. "amex", "millennia"): allow a score of 1
            # only when it uniquely identifies one card — no other card also scored 1.
            if best_score == 1 and sum(1 for s in scores.values() if s >= 1) == 1:
                return best_card
        else:
            # Multi-word query: require at least 2 matching words AND at least
            # half the query words — prevents single generic words in a longer
            # phrase from matching everything.
            if best_score >= 2 and best_score >= len(query_words) / 2:
                return best_card

        return None

    def extract_from_text(self, text: str) -> List[str]:
        """Extract all card mentions from a user prompt."""
        text_lower = text.lower()
        found: Set[str] = set()

        # Pass 1: substring scan with the >= 6-char guard.
        # This handles multi-word card names ("hsbc travel one", "amex platinum travel")
        # and avoids false positives from short generic words like "card" or "gold".
        for alias, card_id in self._alias_map.items():
            if len(alias) >= 6 and alias in text_lower:
                found.add(card_id)

        # Pass 2: if the substring scan found nothing, try resolve() on each
        # individual word of the text (skipping stop-words and very short tokens).
        # This catches short issuer-only queries like "Eligibility for Amex" where
        # "amex" (4 chars) is filtered by the >= 6 guard above, but resolve("amex")
        # succeeds via the exact-alias lookup.
        # Punctuation is stripped from each token before resolving so that words
        # at the end of questions/sentences ("HSBC?", "HDFC.") still resolve.
        if not found:
            for raw_word in text_lower.split():
                word = re.sub(r"[^a-z0-9]", "", raw_word)
                if len(word) < 3 or word in _ALIAS_STOP_WORDS:
                    continue
                hit = self.resolve(word)
                if hit:
                    found.add(hit)

        return list(found)

    def contains_card_reference(self, text: str) -> bool:
        """
        Return True if the text contains any recognisable card or issuer reference.

        Used as a guard before applying session fallback: if the user named any
        card (even partially, like "amex" or "millennia") the session card should
        not be silently re-used — a clarifying question is more appropriate.
        """
        return bool(self.extract_from_text(text))
