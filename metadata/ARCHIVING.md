# Release identity and archiving

The repository is identified as PPG-WS. A content-addressed release manifest
is stored in release_manifest.json and can be regenerated with
scripts/build_release_manifest.py. This fingerprint allows users and reviewers
to verify that the evaluated files are unchanged.

`tree_sha256` is the content-tree fingerprint. `source_revision` is omitted by
default and is recorded only when an immutable revision is supplied explicitly
with `--source-revision`.

For a permanent release:

1. run the full CI workflow and release audit;
2. regenerate the manifest with `--source-revision <immutable-commit>`;
3. create a tagged source archive from that commit;
4. deposit the archive in a DOI-issuing repository; and
5. add the DOI and public repository URL to CITATION.cff.

No DOI or public repository URL is claimed before an archive exists.
