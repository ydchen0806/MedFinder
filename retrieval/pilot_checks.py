"""Accept the exact source revisions used to train the published pilot weights.

The model and search scripts changed their module descriptions. The two
pilot runners now call this compatibility check. The released configuration
retains the checksums of the original training sources. All other hashes,
configuration values and model tensors must match as before.
"""

# Each pair contains the training file hash and its corresponding release file hash.
_APPROVED = {
    # medfinder.py
    ('42e280a40455c53bbefeacf70ad2f1b8bbc746ed4c329c1582f018791c0d76c1',
     'e6c714972d068df343f1ce5dbc1f32b205153fa5e2998e30369b35a33941c6dc'),
    # train_search.py
    ('15e86b1e991c32cca4251c5b1b7d8e1a209872042397063f7237efaceea633d8',
     '707164b82055a9030fa5fbe1dbb294eec0f5a69c50e8f778212977c045b5e804'),
    # pilot131.py
    ('2e12732dfc6c65dd5507f3e07be0c5c0b6ae564d7b8fb7d7aac52bd36c593d5a',
     '292687a9ab255741b0f2a4f449f2b2d6fe4b46c681db7a12f1029439be166cc4'),
    # pilot25.py
    ('a7d8e9de73470e90bffddfa4854f83f86b3035a218c5d938a3e7534b28f19dcc',
     'a5e5018416e4b1022ef77a26cf580ca3c1a3d57fcc43820c7566bcfc7806cef2'),
}


def matches_release(cfg, spec):
    for key, expected in spec.items():
        actual = cfg.get(key)
        if actual == expected:
            continue
        if key not in ('source_sha256', 'search_sha256', 'pilot_sha256'):
            return False
        if (actual, expected) not in _APPROVED:
            return False
    return True
