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
            if len(words) > 1:
                # Try dropping first word (issuer)
                no_issuer = " ".join(words[1:])
                generated.add(no_issuer)                              # travelone credit card
                generated.add(no_issuer.replace(" ", ""))             # travelonecreditcard

                # Remove suffix from no-issuer version too
                for suffix in [" credit card", " card", " credit"]:
                    if no_issuer.endswith(suffix):
                        generated.add(no_issuer[:-len(suffix)].strip())  # travelone

            # Add issuer + product-name combinations, including split compound forms.
            # e.g. "hsbc travelone" → also add "hsbc travel one", "travel one"
            if len(words) >= 2:
                issuer = words[0]
                short_no_suffix = words[1]
                split_product = _split_compound(short_no_suffix)

                generated.add(f"{issuer} {short_no_suffix}")    # hsbc travelone
                generated.add(f"{issuer} {split_product}")      # hsbc travel one
                generated.add(short_no_suffix)                   # travelone
                generated.add(split_product)                     # travel one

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

        # 3. Substring match: query contained in alias (e.g., "travel one" in "hsbc travel one")
        for alias, card_id in self._alias_map.items():
            if normalized in alias or alias in normalized:
                return card_id

        # 4. Word overlap scoring for fuzzy match.
        # Require at least 2 matching words AND at least half the query words —
        # this prevents single generic words like "travel" matching everything.
        query_words = set(normalized.split())
        best_match: Optional[str] = None
        best_score = 0

        for alias, card_id in self._alias_map.items():
            alias_words = set(alias.split())
            overlap = len(query_words & alias_words)
            if overlap > best_score:
                best_score = overlap
                best_match = card_id

        if best_score >= 2 and best_score >= len(query_words) / 2:
            return best_match

        return None

    def extract_from_text(self, text: str) -> List[str]:
        """Extract all card mentions from a user prompt."""
        text_lower = text.lower()
        found: Set[str] = set()

        # Try all aliases as substring searches
        for alias, card_id in self._alias_map.items():
            # Only use "real" aliases (not degenerate short forms) for extraction
            # to avoid false positives like "card" matching everything
            if len(alias) >= 6 and alias in text_lower:
                found.add(card_id)

        return list(found)
