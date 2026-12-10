"""Portable verification of frozen manifests: normalize path KEYS, never file bytes or digests."""
import sys
from pathlib import Path
V3 = Path(__file__).resolve().parent.parent/'uncertainty_v3'
sys.path.insert(0,str(V3))

def portable_keys(mapping):
    normalized = {key.replace(chr(92), '/'): value for key, value in mapping.items()}
    if len(normalized) != len(mapping):
        raise ValueError('Manifest path collision')
    return normalized

def main():
    import session
    original = session.m.hashes
    original_newton = session.newton.hashes
    session.m.hashes = lambda: portable_keys(original())
    session.newton.hashes = lambda: portable_keys(original_newton())
    session.verify(previous=True)

if __name__ == '__main__':
    main()
