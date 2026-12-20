# Compatibility covenant

> **Reference**
>
> **Surface:** v0.13 evidence packs and signed verification receipts.
>
> **Stability:** Original parsing, binding, replay and decision rules remain
> in force for these records.
>
> **Use this page when:** Keeping historical receipts or deciding whether an
> older result meets current requirements.

InvarLock preserves verification and dossier ingestion support for the
v0.13 baseline-versus-subject contract. The recipient decides whether an
authenticated historical result meets today's policy.

## What remains stable

A recipient can authenticate a v0.13 receipt using the expected verifier
identity and fingerprint, pack, policy and independent anchors. Check the
signed verdict separately. An authentic receipt can record rejection.

For full replay, use the original evidence pack. The verifier checks both
artifact identities, the ordered schedule, provider records, metric or
authorized scorer, policy and runtime identities. It authenticates the
evidence signer and recomputes the comparison under the original rules.

The historical result recorded by those authenticated bytes is immutable.
Later software does not reinterpret, upgrade, or silently relabel a v0.13
evidence pack, report, or receipt as a newer contract. A new representation may
embed or reference the historical object, but it must retain the original
format identifier and bytes. Acceptance predicate v2 embeds the exact supplied
receipt-file bytes in `receipt.raw_base64`. The `receipt.digest` field
identifies those decoded bytes, preserving the supplied serialization.

A future dossier can retain a v0.13 receipt as a versioned input while
recording a separate current decision.

## What the recipient decides today<span id="what-remains-a-current-decision"></span>

After authenticating the historical result, apply the recipient's current
policy. For [acceptance attestations](acceptance-attestations.md), check
the following requirements.

- Independent trust records for the envelope signer and receipt verifier.
- Each signer's current authorization and any revocation.
- Separate limits for envelope and evidence age, including clock skew.
- Supported release contracts, signature algorithms and digest algorithms.
- The exact subject supplied by the recipient.
- The technical verdict required by the recipient.

For example, native v1 and v2 receipts lack an authenticated issuance time.
A policy requiring a maximum evidence age will reject such a receipt even
in a freshly signed envelope. The original technical verdict remains intact.

## Compatibility checks for a release<span id="release-blocking-evidence"></span>

The committed v0.13 corpus lives at
`tests/fixtures/compatibility/v0.13.0/corpus.json` and points only to the
immutable package beside it. Its 50-record exact-match case uses a native
v1 pack, v2 comparison report and v1 receipt. Keep newly generated public
examples separate from this historical case. `make compatibility-test`
checks fixture digests, replay under the original rules and signed receipts.
It also tests rejection of tampered, inconsistent and relabeled records.

This covenant is deliberately limited to the tested v0.13 atomic
baseline-versus-subject contract. It does not promise that every historical
algorithm or artifact will satisfy every future recipient policy.
