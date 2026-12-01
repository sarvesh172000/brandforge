Development C2PA signing credentials go here. Never real keys.

Either:
  python -m brandforge.provenance.c2pa_sign --make-test-cert   (offline, no clone)
or copy the c2pa-python test fixtures (docs/03 section 5).

Both are untrusted by design: the root is not on any C2PA trust list, so every
reader reports the signer as untrusted and results/c2pa.json records that.
The generated files are gitignored - regenerate them rather than committing them.

Note: a single self-signed certificate is REJECTED by C2PA's certificate profile.
The signer needs a chain (leaf first, then its issuer), which --make-test-cert writes.
