# K2 Horizon 32B frozen-answer reference

This deterministic archive retains the outcome-blind judge-study inputs and
source mappings for English grounded QA and slot extraction. It contains no
new judge outcomes. Pilot review uses 40 cases per workflow. Final membership
is frozen at 422 QA clusters and 1,288 extraction clusters; final-validation
review uses 80 cases per workflow, balanced across its two strata.

Use this reference to check which answers were selected and how they map to the
original campaign. It is the input archive for a judge study, not a completed
evaluation. A case contains a task and two frozen answers; a source cluster
groups related cases so the pilot and final subsets cannot reuse the same unit.

The archive preserves executable pilot plans and final plans and policies inside
explicit candidate wrappers. These are the original study inputs; the separate
[held-out reference](../k2-32b-luna-xhigh-heldout/README.md) retains executed final
plans and measurements. Changing a rubric must preserve frozen final membership.

You need Python 3.12 or newer, the core InvarLock package and this helper from a
matching source checkout. No API key, collector, model or GPU is needed. From
the checkout root, validate without model calls:

```bash
python examples/judge_measurements_reference.py validate \
  --bundle examples/judge-measurements/references/k2-32b/reference.zip \
  --expected-sha256 4cb747d49029f94240cab93da32880d8619dab24426425fe2592a7a8e02b2830
```

The command prints JSON and exits zero when the retained inputs and mappings
validate. It does not produce judge ratings or an acceptance decision. A nonzero
exit requires investigating the pin or archive mismatch; do not replace the
expected digest with a value taken from the failing archive.

[archive.json](archive.json) pins the ZIP transport and internal reference
manifest. Obtain those pins from an independent trusted copy of the repository.
The command's `--expected-sha256` is the internal reference-manifest digest;
the ZIP transport digest is a separate field in `archive.json`.
Default validation reconstructs retained selection, mappings, contracts and
review sheets from the archive alone. Optional campaign-root validation also
rechecks every original source block, endpoint, protocol and planned QA case.
Internal consistency does not independently authenticate omitted original files.

The [K2 reference guide](../../K2-REFERENCE.md) explains selection, protocol
and construction. Give reviewers only the appropriate sheet under
`reference_review/`. Each sheet contains the frozen rubric, allowed labels
and blank fields for ratings and notes. Withhold source roles and native
scores until the reviewers freeze their labels.

## Source and review history

The [original frozen-answer archive](https://github.com/invarlock/invarlock/tree/v0.17.6/examples/judge-measurements/references/k2-32b)
is the source recorded in both pilots and the held-out study. Its digests are
preserved here so readers can identify the inputs named in those records.

| Original artifact | SHA-256 |
| --- | --- |
| ZIP | `23a41eed57e4c541d0f7f1c0bf12e3b80782fe38e898a95a97ef2ad9d66037a6` |
| Reference manifest | `ee8afde57d48879d9681fe8f3a6a1218aabf371d12b54967eae3246316771363` |

The current v2 archive uses `reference_review` for the selection field and
sheet directory. The layout, explanation and manifest changed. All case IDs,
source mappings, answers, sheet contents, plans and policies stayed identical.
The conversion made no model calls and recorded no new review or approval.

Preserve [source attribution](ATTRIBUTION.md), the
[SGD data license](SGD-LICENSE.txt), and the accurately scoped
[SQuAD software license](SQuAD-SOFTWARE-LICENSE.txt). Complete original publisher
README files and pinned dataset source metadata are inside the archive.

The separate [judge pilot reference](../k2-32b-pilot/README.md) retains corrected
measurements, signed replay receipts and the original incomplete history.
Judge outcomes are separate from the blinded rating sheets.

The [Luna xHigh pilot reference](../k2-32b-luna-xhigh-pilot/README.md) repeats
the same pilot schedule with a different judge configuration and retains a
descriptive comparison. It also contains outcomes, so keep it from blinded
reviewers until their labels are frozen.
