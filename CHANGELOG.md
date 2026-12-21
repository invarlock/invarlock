# InvarLock – Changelog

All notable changes to the InvarLock engine will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Judge preflight shows ratings per answer and flags identical frozen inputs.
  Reports show which scores varied, what the last rating revealed and
  whether shorter schedules would change any checks.
- Judge reports separate changed answers from different ratings on identical
  inputs. Reports also link to cases that moved in opposite directions across
  metrics or declined on several metrics.
- Use `report --compare-with` to spot repeated evidence and follow exact-match
  losses and recoveries across two aligned, signed comparisons. Each report
  keeps its own decision.
- Check the estimated minimum error for a linear rank limit or account for
  a declared axis permutation in optional diagnostics. Use
  `invarlock.diagnostics.paired_settings` in the core package to check
  whether cases cross a loss limit only when two changes are combined.
- The review starter demonstrates gains, regressions and a slower latency
  tail. Reports identify the comparison up front and connect findings
  to filtered cases, local answer differences and a downloadable retest list.
- Review built-in agreement, group uncertainty, source weighting, repeated
  judge ratings and quality alongside timing. Select cases beyond the HTML
  preview with `--case-id`. Use `--insights` or the SDK to export the full
  case table without copying the original answers.
- The report heading shows changed settings alongside the comparison.
  Follow findings to matching cases, inspect measurement gaps by side and
  search the full retained case list offline. On phones, open supporting
  checks from the result. Screen reader links announce the group and count.
- GitHub Actions job summaries show verification, policy and unmet checks
  for native gates and for captured, judge and evidence-set verification.

- Start a local comparison from CLI help. The starter prints commands for
  the generated files. The first report screen shows limits, scoring
  caveats and a next check. HTML adds direct links to results and suggested
  cases, copyable case IDs and compact comparisons on phones.
- Reports and client guides distinguish unsigned local evidence from signed
  evidence that recipients can verify with their own trust inputs.

- Reports now highlight repeated answer changes, groups with high regression
  rates, shared sources and individual timing changes. Review side-by-side
  differences, outliers and a shortlist of cases to retest without changing
  the recorded decision.

- Default reports show per-case changes, formatting sensitivity, recurring
  regressions and evidence gaps. Compare quality with retained latency,
  memory and token measurements, and filter cases offline in HTML. Client
  briefs and reviews link to the same findings in the technical appendix.

- Measure lost gate mass and optionally the raw and gate-weighted output
  magnitudes of experts rejected during capacity admission.

- Compare mixture-of-experts routing by token and expert ID. The optional
  observation reports changes in assignment, gate weight and expert load,
  including tokens that lose every expert and assignments over capacity.

- Add optional rounding error and signed accumulator overflow observations.
  They distinguish individual wrapping additions from errors that remain
  in the final sum and leave acceptance decisions unchanged.

### Changed

- Captured reports reuse run identifiers checked against the evidence files.
  Opening a captured report also skips loading the judge collection modules.
  Pairing compares simple text metadata without encoding each field as JSON.

- `evaluate --init` creates the same 80-pair review with or without `--json`.
  Use `--example classification` for 40 matching pairs. Validators of setup
  JSON must accept `review` in `details.example` for the default starter.

- Hugging Face likelihood scoring builds the token history once for
  multi-token targets. Each prediction still uses the same context window.

- Strict Hugging Face loading rejects GPT-2 checkpoints with attention
  masks that have no matching tensor in the loaded model. GGUF requests
  require CPU thread count and both prompt batch sizes.

- Large paired comparisons use NumPy for scalar resampling when available.
  The default installation still computes the same intervals with Python.
  Captured record validation checks keys and field values together.

- Four public examples now use signed imports of recorded observations.
  Each import has a new request, signature and receipt. The model outputs
  and policy results are unchanged.

- Speed up mixed-sign variance and rounding error summaries for large
  arrays that support exact block sums.

- Reduce the time to sum gate-weighted expert losses when individual
  products underflow. Totals and averages still round independently.

- Read small evidence files without reserving the entire size limit. If a
  file grows, reads stay bounded and the original identity checks apply.
  Extremely large limits can now work for small files without overflowing
  the requested read size. Comparison records use the same buffer limits
  with less repeated traversal.
- Limit case selection memory to the requested IDs, even in large reports.
  The report formats share publication checks and retain the requested case
  order within each metric.
- Compute judge intervals with a running exact sum and collapse complete
  repetitions once per unit. The pilot example now checks each saved analysis
  against the fresh signed replay before reporting it. It no longer repeats
  the full replay to retrieve the same analysis.
- Reuse the validated pairs and work limits within one captured evaluation.
  Preflight and execution each load current inputs. Publication checks the
  serialized evidence again and verification independently rebuilds the
  comparison from those files.
- Share native import and worker receipt checks while reading imported
  evidence again after preflight. When wins and losses differ by at most one,
  the exact two-sided test returns a probability of one without summing
  the binomial tails.
- Validate case-pinned runs once per comparison, evidence load or judge
  replay. Each operation still checks both runs against the full planned
  case set, including inputs, expected values and metadata.
- Use each captured run's canonical bytes for size and digest checks when
  loading evidence. Verification still checks schemas, record identities,
  input projections and bindings, then independently replays the comparison.
- Speed up canonical size checks for long lists of token IDs while preserving
  the encoded bytes, digests and memory limit.
- Reduce time and memory use for comparisons with overlapping slices.
  Metrics in each slice share the paired records and compute the bootstrap
  seed only when needed. The full policy still counts toward the work budget.
- Align documentation titles with navigation and give each page type a
  consistent opening. The assurance notes walk through a verified rejection
  and explain how to check pairing, uncertainty and the limits of a decision.
- Show the paired interval from a retained comparison and make the evidence
  and trust diagrams readable on phones. Clarify which checks run during
  evaluation, verification and reporting for each evidence type.

### Removed

- Native verification, reporting and acceptance no longer support
  comparison reports v1 or v2. This ends the v0.13 compatibility commitment.
  To generate report v3, import the original provider observations and
  paired records or run a new evaluation.

- `verify_signed_verification_receipt` no longer accepts `require_signed`.
  Unsigned inputs always return an error explaining the missing signature.

- The K2 frozen-answer and pilot examples now read only v2 bundles. Use
  the supplied archives directly. The separate upgrade command was removed.

- Client handoffs require `client-review-context-v2`. Use the single
  `context.example.json` template to specify intended use, exclusions,
  conditions and the owner’s decision state.

### Fixed

- Captured evaluations clean up incomplete staging directories after setup
  failures and preserve other writers’ files when publication fails.
- Judge replay reports validation errors for malformed Inspect versions
  and runtime provider receipts. Collection also checks that the Inspect
  version is a string.
- Vision-text scoring closes the image when the chat template fails or
  returns no text.
- Native reports now return a validation error before writing output when an
  array or object replaces the comparison kind, verdict or reason for
  unavailable perplexity.
- Podman runtime builds read the Dockerfile from the authenticated archive
  even when a different file exists in the working directory.
- Live judge collection discards responses that arrive after the request
  deadline, including when the provider suppresses cancellation.
- The answer capture example stops scheduling work after a failed call,
  rejects late answers and requires a complete pair before publishing runs.
- The TensorRT-LLM runner rejects boolean rank counts in engine mappings,
  matching the checks performed during inspection.
- Maintained Inspect and Evidently qualification uses the same compatible
  dependencies as the boundary checks. The Python evaluators run in isolated
  environments so packages in the calling environment cannot mask missing
  dependencies.
- Judge collection rejects malformed runtime and OpenAI-compatible
  checkpoints before making any further calls.
- Retained Inspect requests with oversized integer sampling values now produce
  a validation error for `temperature` or `top_p` instead of an overflow.
- Subprocess output stops before a chunk would exceed the configured byte
  limit, including when output is streamed to a file.
- The evaluator qualification example requires positive integer record
  counts. The ModelKit example rejects a recipient result when its JSON
  status or acceptance flag disagrees with the process exit status.
- OCI cleanup now checks the worker output directory's identity before
  changing permissions. A replacement detected at that check keeps its
  original permissions.
- The vision-text example now finds its trust helpers when launched with
  `PYTHONPATH=src`, including preparation with caller-owned signing keys.
- The prepared TensorRT-LLM example finds its shared helpers through
  `make example-tensorrt-llm-prepared` and when launched directly from
  another working directory.
- The SPDX example rejects arrays and objects in type fields with a clear
  validation message.
- Verification checks each local run record against the declared input
  mapping. It rejects missing or extra content, mismatched roles and
  reordered input parts.
- Reports keep recurring answer changes and their case links visible
  alongside judge findings and earlier comparisons.
- Incomplete judge reports identify missing ratings and recommend more
  units only for a shortfall. Zero change limits display as `0`.
- Report checks convert rates such as `0.555` to `55.5%` without extra
  digits from floating-point multiplication. Close limits remain distinct.
  The HTML summary gives longer scores room to fit on one line.

- CLI help keeps all three commands visible and lists positional arguments
  under their own heading across supported Typer installations.

- Native receipt creation, verification and acceptance reject malformed
  verdict fields consistently. A successful receipt requires an explicit
  policy pass.

- When an acceptance envelope contradicts its authenticated receipt, the
  decision reports the receipt’s technical verdict and rejects the envelope.

- The Inspect AI, OpenAI Evals and LM Evaluation Harness launchers now
  find their local helpers when run directly from another directory.

- The policy engine example checks that the declared receipt format
  matches the signed receipt and that the contract is supported.

- Reject MLflow tables where a plural column name causes one column to
  supply both the predicted answer and its reference.

- Keep small residuals in mixed-sign variance means and in gate-weighted
  expert output totals. Respect caller settings for NumPy arithmetic
  when normalizing inputs with very different magnitudes.

- Distinguish close baseline and candidate scores, interval endpoints
  and limits in the summary. Keep near-perfect accuracy below 100%.

- Keep units on exported 95th-percentile latency, distinguish nearby
  percentiles and retain seconds when conversion would hide a change.
  Group reference ranges include the observed rate even when every
  case regressed.

- Show captured likelihood scores, the ratio and any unmet upper limit
  in GitHub Actions verification summaries.

- Preserve correlations when column means round to an endpoint or tiny
  squared deviations lose precision. Both covariance methods use the same
  corrected standardization.

- Preserve small residuals in the signed mean rounding error. Accept mixed
  Python and NumPy integers for overflow terms and expert IDs without
  rounding them through floating point.

- Show distinct values when an interval barely exceeds its limit. Use the
  comparison's scoring precision for recorded case outcomes throughout a
  report. The terminal now reserves 0% and 100% group regression rates for
  exact counts.

- Captured preflight now checks the original inputs and projection settings
  for each pair. It rejects mismatches before scoring, even when both
  projections selected the same text.

- Keep small changes in loss and perplexity visible when rounding a ratio
  would suggest no change. Fix an HTML chart failure for very small limits.

- Correct the mean in a scalar variance summary when rounding puts it
  outside the range of nearly equal values.

- Show extra decimal places when rounding would hide rare changes, show a
  partial count as 100%, or make distinct regression rates look equal
  in group and source comparisons.

- Apply the exact integer range check to scalar tensors mixed with floats
  in rounding, routing and capacity drop diagnostics. Previously, a change
  of one could disappear during conversion.

- Reject booleans mixed with numbers in diagnostic inputs. Previously,
  a flag could count as a measurement, an expert ID or an increment.

- Keep credit for matching JSON fields when another answer field contains
  an unpaired Unicode surrogate. Previously this stopped the comparison.

- Reject masked entries in diagnostic inputs. Previously, the values stored
  under a NumPy mask could change an observation.

- Preserve rank, stable rank and condition number for very small matrices
  by computing them before rounding singular values back to the input units.

- Keep metric and slice names distinct in captured comparison reports when
  formatting would give different results the same label.

- Keep distinct policy values visible when converting to percentages
  would show a false tie. Accuracy checks and captured binary results
  use the original scale in these cases.

- Explain why a positive McNemar p-value can appear as zero in the
  technical details of an exact-match report. The recorded value and
  decision stay unchanged.

- Point reviewers to a case with the highlighted repeated answer, even
  when the most frequent transition ends with a different answer.

- Flag repeated or missing source identifiers for each supplied field
  in case reports. The warnings show counts without exposing ID values.

- Preserve the local answer capture error when the pipeline process group
  exits during cleanup. Report permission failures if the group still
  exists or its exit cannot be confirmed.

- Preserve small standard deviations even when the variance rounds to
  zero. Scale tiny differences before squaring to avoid losing or
  overstating small population and sample variances.

- Report finite scalar variances even when squaring a deviation or adding
  the squared deviations would overflow. Identify which variance is too
  large if the final result cannot be represented.

- Correct inflated population variance, sample variance and standard
  deviation for closely spaced values in the scalar variance diagnostic.

- Exclude constant columns from covariance diagnostics even when their mean
  rounds or overflows. Reuse the input copy during normalization and report
  an error if a varying column's deviation rounds to zero. Constant inputs
  now have exactly zero population variance.

- The Changed answers page now opens the largest group of lost matches
  when exact matches decline or the exact-match metric reports a regression.
  The headline follows the selected group.

- Reject integers outside the exact float64 range in mixed numeric
  sequences for rounding, expert routing and capacity drop diagnostics.
  Previously, conversion could hide a difference of one.

- Correct two documentation examples that showed a passing loss ratio
  despite an interval wider than the policy allows. The decision rule
  itself is unchanged.

## [0.17.6] - 2026-12-13

### Added

- Add `make docs-examples` to run offline CLI and Python examples from the
  guides and check their decisions, signed receipts and reports.
- Add a policy check page with labeled limits, uncertainty intervals and
  links to the checks behind each result.
- Add an interactive comparison of gained and lost literal matches in
  captured handoffs. Inspect punctuation changes separately. Case IDs are
  shown by default. Use `--include-scored-answers` with `report --package`
  to include short answers cleared for sharing.

### Fixed

- Report out-of-range runtime scores and likelihood totals as validation
  errors. Mark optional perplexity unavailable if its arithmetic overflows.
- Identify invalid trust-profile and hosted service fields without repeating
  rejected values in their schema errors. Keep long validation messages short
  enough to show the field and the reason for rejection.
- Keep evaluator qualification JSON readable when an observation-only result
  fails the authority requirement. The command still exits 3.
- Include the worked report builder and exporter in local example coverage.
- Correct the schedule digest and Langfuse receipt command. Show when the
  example grader fails preflight and how to preserve retained source IDs.
- Show the interval bound used to calculate how far a failed comparison
  exceeded its policy limit in the decision brief, full review and policy chart.
- Fix missing imports and paths in the Python examples for loading a request
  and verifying a native evidence pack with a trust profile.
- Run receipt checks even under optimized Python in the verification examples.
  Report a verified but inconclusive judge decision separately from replay errors.

### Changed

- Hash scoring records in small batches and reuse the draw numbers for
  paired intervals. Record order, hashes and interval calculations stay the same.
- Stream files into handoff, summary and delivery ZIPs to keep memory use
  low when packaging large evidence files.
- Build case summaries without sorting the retained records for each metric.
  Each example still shows the smallest record ID in its category.
- Use the same name and ABI checks across the three provider conformance
  commands. K2 image preparation now uses one bounded file reader for
  build inputs and package metadata.
- Lead model change reports with the observed difference, uncertainty
  interval and distance to the policy limit. Keep unresolved checks visible
  and let readers expand passed checks or print them with the report.
- Warn senders in the terminal and package README that the handoff ZIP
  retains the original evidence even when the report shows only case IDs.
- Identify the release manager by role across the service handover and text
  completion examples. Use the task name in each report heading and keep
  the explanation of the examples in their README.
- Give release owners a shorter decision brief with the next action,
  scope and recipient status. Show the scope first for exceptions.
  Keep the case distribution in the full review. The verification guide
  separates the receipt status from the recorded policy result.
- Use the same navigation and current-page indicator across review pages.
  Label the model under comparison as the candidate in score tables.
- Surface unresolved captured results first in the terminal. Group scores
  and bounds by available width and use `--explain` for the full comparison.
  Help and verification errors point to the next command or missing inputs.
- Lead Markdown briefs with the owner's decision and next action when both
  are concise and the scope is explicit. Show restrictions before exceptions.
- Improve keyboard focus in high contrast and request document tags and
  bookmarks for PDF exports.
- Start the README and PyPI guide with a complete checkout and a 50-case
  offline check. Explain the difference between verifying evidence and
  passing policy beside the output. Preview the report in both guides
  and on the documentation home page.
- Show how four extra exact matches hid nine losses in a separate 400-case
  Mistral review. Expand the animation or download the video to inspect
  punctuation changes and missed answers.
- Clarify which quickstart file records verification and why the standalone
  comparison report still reminds readers to verify independently.
- Skip a second schema check when an evaluation request has no overrides.
  Check both the original and the effective request when an override is supplied.

## [0.17.5] - 2026-12-12

### Security

- Remove LangChain from the restricted Evals Match package so its CPU and CUDA
  images no longer depend on `orjson`. The native Match scorer is unchanged.
- Replace `orjson` in the restricted K2 example with a strict JSON adapter and
  refresh the Ubuntu package pins. The runtime image still requires separate
  security review and GPU qualification.
- Raise the `filelock` minimum to 4.5.1 for maintained tools and runtimes,
  including the cache locks used during model preparation.
- Update the locked process and WebSocket dependencies used by Promptfoo
  while keeping the evaluator version unchanged.
- Update the Markdown linter's `minimatch` dependency to 11.0.10 and raise
  Python `semver` to 3.1.3 in the project and Inspect AI locks.

### Added

- Show how far the relevant interval bound falls inside or outside the policy
  limit in client briefs when the margin can be displayed reliably.
- Show matches lost and gained in client briefs for complete exact-match
  comparisons when the totals agree with the reported scores. The HTML
  brief lists up to 20 case IDs per group. Markdown shows the counts only.

### Fixed

- Correct the verification lab's runtime mismatch example. A pinned signer can
  still yield `integrity_ok: false` when the expected runtime differs. The lab
  now checks the exit code and rejection reason so unrelated errors stop it.
- Correct the HTML and Markdown verification guides. Exit 7 means verification
  completed without acceptance. Each guide now identifies the separate exit
  codes for verification failures.
- Use the owner's decision and the recorded policy result to label exceptions
  in HTML briefs and reviews. A rationale alone no longer triggers the
  “Owner exception” heading.
- Flag failed or unavailable checks for review even when the metric passed.
  Show required findings before advisory ones.
- Count paired likelihoods and missing results separately in captured loss
  reports. Earlier reports could label a pair as unchanged when neither run
  generated an answer.

### Changed

- Put the CPU quickstart and worked release decisions at the top of the
  README and documentation. Separate offline examples from live model runs
  and show how to run the offline handoff on macOS.
- Separate the owner's decision, the policy result and receipt verification
  in client reviews. Show individual gains and losses alongside the net change
  when the retained records support the breakdown. Briefs and package
  manifests now use the same receipt status.
- Read token IDs in batches when computing normalized negative log-likelihood
  with Hugging Face Transformers. The scorer reuses the target IDs checked
  during decoding and preserves the scoring formula.
- Explain how reviewers can use saved requests and responses to replay scoring
  and check a hosted comparison. These records cannot establish the provider's
  hidden weights, internal instructions or overall model safety.
- Simplify the evaluation and runtime guides. Clarify which inputs authenticate
  a saved verification receipt and what CI uploads when verification fails.
- Refresh pinned workflow actions, CSpell and markdownlint.

## [0.17.4] - 2026-11-15

### Security

- Raise `dnspython`, Soup Sieve and OpenTelemetry API to patched versions in
  maintained dependency locks, and preserve their minimum versions during
  regeneration.
- Reject small-order Ed25519 public keys and signature points consistently across
  evidence, receipts and acceptance attestations, including standalone recipient
  examples. This closes verification with an explicitly trusted small-order key;
  it does not change the requirement to supply independently approved trust inputs.
- Update vulnerable documentation and evaluator dependencies and preserve the
  `pyasn1`, `langgraph` and `langgraph-sdk` security floors in maintained locks.

### Fixed

- Keep Inspect SDK capture compatible with its pinned evaluator by selecting
  agent-client-protocol 0.12.1, which provides the required `acp.helpers` module.
- Preserve small target losses in Hugging Face scoring by using higher precision
  for loss calculation, preventing low-precision rounding from producing false zero
  losses. Existing zero-denominator and insufficient-evidence rules still apply.
- Recheck the staged directory's file inventory immediately before publication,
  rejecting added or removed entries even when directory metadata appears
  unchanged.

### Changed

- Refresh documentation tooling, including CSpell, KaTeX and markdownlint.
- Update pinned workflow actions and their installer regression checks.
- Give decision briefs distinct state panels, prominent conditions, labelled
  evidence records and the existing InvarLock visual identity in HTML and print.
- Preserve full review restrictions, prioritize every blocker and explain exact
  threshold failures. Share generated facts, quality requirements and distinct
  evidence-authentication and recipient states across client package formats.
- Add structured owner decisions with explicit exceptions, independently checked
  receipt snapshots and companion-dependent PDF delivery with complete renderer
  and output identities. Keep canonical evidence and recorded verdicts unchanged.

## [0.17.3] - 2026-10-27

Supersedes the unpublished `0.17.2` tag, whose release build stopped at the
dependency-security gate. The changes documented for `0.17.2` are retained.

### Security

- Raise `dnspython` to at least 2.9.0 in documentation tooling and maintained CI
  locks for GHSA-45c3-73f7-pv4m, and preserve the floor during regeneration.
- Raise the MessagePack floor for security tooling to 1.2.3 and refresh its
  hashed locks to 1.2.4 for GHSA-j586-36cw-2gc2. Preserve the floor during
  future lock regeneration.

## [0.17.2] - 2026-10-27

### Added

- Add reusable client handoff packages through `report --review-context --package`
  and `build_client_review`. Include a concise decision brief, full attributed
  review, technical appendix, recipient verification guide, unchanged evidence,
  file inventories and ZIP. Missing owner decisions remain pending. Optional
  historical receipts retain their bytes and are labeled as unverified attachments;
  recipient verification uses separately approved inputs and a new result.

- Add client-review examples with separately attributed fictional
  context, recommendations, decisions and follow-up actions around retained real
  comparisons. Each package includes HTML and Markdown reviews alongside original
  signed evidence, a receipt, public keys, source references and a file-hash
  inventory, with a ZIP copy of those files.
  Authored commentary does not change evidence or grant recipient approval.

### Changed

- Refresh pinned GitHub Actions for Python and uv setup, CodeQL analysis, and
  package publication. Keep the pinned uv version and hash-locked dependency
  installation checks.
- Redesign native, captured, judge and combined HTML and Markdown reports around
  decision context, the scoped policy result, numbered findings, limitations and
  the next review action. Link findings to supporting records and preserve the
  distinction between a passing comparison and suitability for an application.
- Preserve review explanations and all metric tabs when printing reports, with
  A4 and US Letter layouts, page numbering and readable monochrome output.
  Improve keyboard navigation and narrow-screen presentation. Browser and print
  checks cover Chromium; they do not establish full accessibility conformance.

### Fixed

- Return a structured numeric-range error when paired score differences or
  bootstrap sums overflow, without publishing evidence. Preserve finite-result
  behavior and document binary64 rounding, underflow and zero-denominator limits.
- Accept a late subprocess signal-permission error only after confirming that
  the process group has exited. Preserve execution and cleanup errors for live
  or unverified groups in integration examples.

### Security

- Upgrade maintained `filelock` and setuptools locks above their advisory floors,
  and preserve those floors during regeneration. Remove the unused Snowflake
  connector from the restricted local Evals Match profile so patched `filelock`
  can be installed without unrelated dependency downgrades.
- Patch the Promptfoo integration's HTTP, URI, address, and schema dependencies
  while preserving the pinned evaluator archive and omitting unused integrations.
- Upgrade pip to 26.2.2 and uv to 0.13.4 for their independent certificate-bundle
  fixes, including hashed bootstrap and audit locks, CI selections, and the
  authenticated K2 installer wheel. Application `certifi` updates remain separate.

## [0.17.1] - 2026-10-23

### Changed

- Shorten onboarding, report and example guidance, consolidate repeated
  verification boundaries, and link to detailed acceptance and security contracts.
- Update runtime qualification commands and packaging guidance, and make the
  native-judge starter's documentation links work outside the source checkout.
- Reduce CI and release verification time by rebalancing test groups, distributing
  tests with work stealing, and running independent package and evaluator checks
  in parallel. Preserve the test inventory, SDK checks, and coverage thresholds.
- Reduce CI dependency setup and cache transfer time with hash-locked `uv`
  installs, a smaller coverage reporting environment, and removal of oversized
  shared package caches. Retain package integrity and installed dependency checks.
- Refresh pinned workflow actions for environment setup, artifact transfer,
  CodeQL analysis, and supply-chain scorecards.

### Fixed

- Install the pinned `uv` tool in release coverage jobs so dependency-installer
  regression checks run during candidate and tagged-release validation.
- Check external documentation links through the rendered site instead of raw
  Markdown, allow the scheduled link check to run manually on a branch, and
  point canonical documentation URLs to the published `latest/` directory.
  Refresh redirected citations to their primary-source destinations.
- Include the generated package README and third-party notices in runtime-image
  build inputs, preserving the wheel description and source-distribution notices.
- Map the current CI runner label in local `act` configuration and document the
  local container's different Ubuntu version.
- Captured comparisons now classify non-string text answers and null numeric
  answers as unavailable, retaining their IDs and returning insufficient evidence
  for affected metrics and slices. Empty text, wrong answers, JSON null, recorded
  zero scores, and likelihood-only records keep their metric-specific meaning.
  Independent replay applies the same rule; older packs whose comparisons relied
  on zero-scoring unavailable answers fail replay consistency. Preserve those
  signed packs and produce a new assessment from the retained runs.
- Clarify native API omission errors, post-publication runtime import checks,
  sequential report outputs, and CI artifacts after failed verification.
- Restore Evidently capture compatibility by pinning pandas 3.0.6 in the live
  capture environment; the retained SDK imports a private helper removed in
  pandas 3.1. Use that compatible environment for the batch-semantic check too.
  Preserve the historical SDK qualification lock and evidence.

### Security

- Upgrade maintained Pillow, `certifi`, virtualenv, OpenTelemetry, and Markdown
  parser dependencies to patched releases. The `vision-text` extra now requires
  Pillow 13, and installed HF audits bind the refreshed dependency lock.
- Upgrade maintained `aiohttp` locks to 3.14.4 and its required `yarl`
  dependency to 1.25.1, resolving three dependency audit findings.

## [0.17.0] - 2026-10-10

### Added

- Add an offline contribution recipe that preserves exact unit weights and
  explains the difference between retained-score arithmetic and a supplied
  report total without changing signed evidence or acceptance.
- Explain infeasible qualification quotas with a group-capacity witness, report
  the resource allowances limiting Inspect judge admissions, and identify the
  first conflicting evidence-set binding without relaxing existing checks.

- Add an explicit smaller-Gram covariance diagnostic for wide arrays, with
  allocation size and distance from the theoretical upper reference edge.
  Document aligned-array and covariance-difference recipes and their limits.
- Add a bounded Python helper for hypothetical subject-outcome edits under the
  current native exact-match policy. It reports a replayed minimum-distance
  witness or an explicit search limit without changing the official verdict.
- Add an offline source-error correction scenario with linked original and
  replacement receipts and a review list for a supplied dependency graph.
  Clarify correction authority and independent-unit provenance in assurance docs.

- Add an offline hosted-service reassessment example that produces two signed
  comparisons and independent receipts while preserving the earlier evidence
  byte-for-byte. Document the separate meanings of later observations, changed
  recipient acceptance and correction of an erroneous assessment.

- Show judge interval-width forecasts before collection, including unattainable
  precision limits and the independent-unit count sufficient for a width
  guarantee. Forecasts are advisory and preserve existing readiness and policy
  decisions.

### Changed

- Require the GitHub Actions `release-branch` check for main promotions. Accept
  only versioned release branches from the same repository; route other changes
  through staging while preserving existing code-owner reviews and CI gates.

- Run release artifact checks alongside six coverage groups, then enforce
  combined coverage before attesting a tagged candidate.
- Align user guides, assurance pages, tables and diagrams with current
  verification contracts and the limits of advisory diagnostics and examples.

- Select Ubuntu 26.04 explicitly for all automatic and manual hosted Linux CI
  and release workflows. Keep standard and full manual CI runs in separate
  concurrency groups.

- Adapt the pinned LightEval registry to the current Hub search argument during
  isolated capture setup, preserving actual API results and SDK execution
  without downgrading dependencies.

- Bound captured-file read allocations by the checked file size plus one byte,
  preserving payload ceilings and file-change detection. This reduces temporary
  allocation for small files without promising a total-memory bound.
- Require rejection beyond active policy boundaries in regression tests, alongside
  equality, monotonicity and paired-gate checks. Exercise collector accounting
  across admissions, completions, reconstruction and rejected mutations.

- Limit the RMT diagnostic's square Gram allocation to 128 MiB by default.
  Inputs that previously exceeded this allocation now raise `DiagnosticInputError`;
  callers can select `smaller_gram`, reduce the input, or set an explicit larger
  `max_gram_bytes` budget. The limit does not bound total process memory.

- Update CSpell to 10.3.6 and KaTeX to 0.19.0, and refresh the pinned workflow
  action releases.

### Fixed

- Accept both Click and Typer context types in CLI command ordering while
  preserving the public command order.
- Synchronize the packaged native-judge starter with the maintained example
  guidance delivered by `evaluate --init`.

- Keep hosted workflow temporary files on the runner's work disk to avoid
  Ubuntu 26.04's quota-limited `/tmp` RAM disk during combined test and build runs.

- Locate the workspace interpreter with shell built-ins when `PATH` contains only
  candidate interpreters, including when invoked from outside the repository.

### Security

- Replace the documentation lint CLI to remove its unpatched `braces` dependency
  and pin patched YAML, TOML, Markdown, and nested KaTeX dependencies.

- Refresh maintained Python and Promptfoo dependency locks to patched releases.
  Update the Inspect evaluator image to the supported 0.3.263 release so its
  dependency requirements permit the filesystem fix. Preserve historical
  evidence and existing dependency-audit enforcement.

## [0.16.3] - 2026-09-22

The v0.16.2 tag was not published to package indexes; v0.16.3 is the first
distribution containing the changes below.

### Added

- Add `openai-compatible-judge` for explicitly configured vLLM, Ollama, LM Studio
  and compatible Chat Completions services. Retain bounded requests, responses,
  endpoint identity and checkpoints for offline verification, with dedicated
  credential configuration and an endpoint setup example. Service observations
  do not substitute for direct local artifact authentication.

- Add native local judge collection through `runtime-provider-judge` for
  `hf_transformers` and `llama_cpp`. Bind the complete local artifact identity,
  pinned offline runtime, exact judge request and retained provider
  observations for independent verification without model execution. Include
  fixed generation controls, bounded collection, durable checkpoints and a local
  judge setup example. Support explicit plan-bound canonical JSON or ChatML
  prompt rendering, with matching offline replay and role-delimiter checks.

- Allow Python judge collectors to stop after completed, durably retained batches
  and resume the same plan without resetting call or budget accounting.

- Add dedicated native export mappings for all 19 maintained evaluator
  ecosystems through direct `evaluator-native-json` imports or the optional
  `engine.export_evaluator_result` helper and `evaluator-json` envelope. Include
  complete case checks, attributed numeric metrics, metadata slices and a shared
  offline preflight, scoring, verification and reporting path, tested with actual
  SDK exports through separately installed recipients.
  Exercise complete retained Luna judge studies through the installed workflow,
  preserving both passing and insufficient-evidence outcomes and rejecting
  altered measurements.
  Add actual SDK callback tests and a bounded fresh-execution campaign with
  preserved task ledgers, explicit likelihood capture bindings and independently
  installed recipients. Fresh model/provider qualification remains separate
  from controlled-callback tests and retained replays. Retain the Mistral 7B
  sentinel across all 19 profiles and 114 scorer/import journeys, including
  original blocked judge attempts and independently replayable results.
  Add controlled HTTP task capture with original response retention, service-bound
  likelihood replay, and separately bounded extended judge campaigns.
  Retain deeper Inspect, Harness, Promptfoo and Langfuse qualification with 576
  fresh model executions, 32 verified exact-match/NLL comparisons, 1,288 usable
  judge ratings and 24 verified judge comparisons. Include live stop/resume and
  budget controls without replacing policy rejections or insufficient evidence
  with favorable results.

- Retain signed Docker and Podman CUDA execution references for native scorers,
  TensorRT-LLM and vision-text, with compact offline replay and frozen provenance.
- Add a maintained Langfuse experiment-export parser with explicit source and
  item identities, scorer-specific measurements, and offline verification.
- Add a real ModelKit handoff journey and exact GGUF file mapping inside the
  verified package, including recipient policy and delivered-model checks.

- Support explicit OpenAI, Anthropic, Google and OpenRouter judge collection
  profiles through the optional pinned SDKs, with provider-specific credentials,
  endpoint validation and offline SDK transport tests.

### Changed

- Balance example coverage across three groups, run minimum-Python tests and
  installed-package checks concurrently, and remove duplicate runtime and
  release test execution while preserving test inventories and coverage gates.
  Validate release branches through their pull requests instead of also starting
  duplicate push checks.

- Move judge collection into the core package. The `invarlock[judge]` extra now
  installs the pinned provider SDKs directly; collection imports use
  `invarlock.judge_measurements`.
- Consolidate diagnostics and all maintained runtime providers into the
  `invarlock` distribution. Optional dependencies are exposed through the
  `diagnostics`, `vision-text`, and `judge` extras. Hugging Face inference
  dependencies remain in authenticated runtime images and the repository `hf`
  dependency group.
- Return the shared `invarlock/evidence-report-v2` result for native reports in
  every output format, including terminal and HTML. Output destinations are
  recorded in `requested_outputs` and `written_outputs`.
- Require structured runtime input parts and complete Harness capture provenance.
  Direct Python callers must supply the canonical input parts instead of relying
  on the former text-only constructor behavior.

- Move contributor, CI, documentation, build and security tools into reusable
  dependency groups, separate from published product extras.
- Resolve runtime options once using an immutable environment snapshot. Explicit
  command options take precedence over environment settings with or without a
  profile, including conflicts between common options and side-specific values.
- Share report destination validation and publication bookkeeping across evidence
  families, while rendering only requested outputs and preserving their contracts.
- Use one authenticated release publication path for the core artifact pair.
- Render HTML reports with one consistent light palette across browser and
  operating-system color preferences, including printed output.

### Removed

- Remove the separate first-party add-in distributions and the old judge import
  namespace. Release builds now contain one wheel and one source archive.
- Remove obsolete Python entry-point discovery fallbacks, the unused signed-receipt
  alias and the old native report result class. No forwarding aliases are provided.

### Fixed

- Require the true end of string in anchored contract patterns so a trailing
  newline cannot satisfy an otherwise exact identifier, digest or path match.

- Accept reference-free LightEval generative records without inventing gold
  answers, preserving judge availability and explicit missing-reference limits
  for exact match and normalized NLL across both import routes.

- Scope explicitly authorized judge network access to collection, preserving
  native execution isolation and restoring the guard after failures or cancellation.
- Execute native local-judge comparisons inside the declared offline container,
  with matching image and device bindings for the baseline, subject and judge.
  Reject incompatible runtime controls before model execution.

- Accept complete Podman image IDs in authenticated builds and example workflows
  while retaining strict source, image and filesystem checks. Temporary registry
  cleanup also preserves image tags whose ownership has changed.
- Support explicit Docker and Podman selection in TensorRT preparation, including
  access to generated artifacts under rootless container engines.
- Reject unsupported native batch sizes during preflight before model execution.
- Make report summaries show the observed comparison, distinguish judge rubric
  scores and independent units, and retain supporting counts in Markdown and HTML.
  Present metric and scope names as readable labels while retaining exact
  identifiers in technical details and machine outputs. Explain interval methods,
  paired outcomes, percentage points and the endpoint checked by each policy.
  Lead with the recorded outcome, distinguishing passing requirements, observed
  losses and uncertainty that prevents a pass. Explain missing results, count,
  precision and score requirements without repeating verdict headings; identify
  advisory and combined outcomes and use each captured interval's recorded level.
  Label measured judge precision failures correctly and keep decision-check
  columns visible in desktop reports without changing retained results. Show
  capture-bound model identities and multiple recorded datasets when available,
  rejecting contradictions with attributed artifacts or legacy identity fields.
  Show the judge's model, service endpoint, response format and local prompt
  format where applicable, distinguishing service-reported identities from
  authenticated local artifacts.
- Reject exact-match reports whose side means contradict their paired outcome
  counts, even when the reported difference remains consistent. Reject captured
  reports whose recorded pass contradicts an available displayed requirement.
- Keep provider retries within admitted judge attempts, reject ignored settings,
  and validate reported usage before charging a collection budget.
- Apply the resolved environment snapshot to optional runtime resource bindings.
- Update AnyIO to 4.14.2 in affected CI and runtime locks to address TLS hostname
  validation and process-pool blocking advisories.
- Update the documentation dependency SoupSieve to 2.9.2 to address selector
  parsing denial-of-service advisories.
- Bind live judge provider requests to the approved model, prompt, tools,
  sampling and output controls before retaining their measurements. Reject
  unqualified provider model families during preflight, before paid calls. Reject
  compatible-service completions whose reported token use exceeds the approved
  per-call limit in both collection and offline replay.
- Require a private per-run capability before the local HTTP example dispatches
  a task, while preserving offline replay of its earlier retained captures.
- Validate ModelKit journey source paths, trusted key identities and GGUF
  selectors before transferring files or invoking the kit.
- Close the release artifact inventory over all files and directories, and lock
  the required Promptfoo SDK test dependency closure.
- Reject overlong Hugging Face text and vision inputs before generation, enforce
  TensorRT-LLM batch capacity, and avoid blocking on non-regular pinned files.
- Require internally consistent native OpenAI Evals run identities while
  preserving the separate InvarLock capture identity.

## [0.16.1] - 2026-09-16

### Added

- Install live judge collection with `pip install "invarlock[judge]"`, including
  the matching collector and pinned SDKs. Offline analysis of retained judge
  measurements, verification and reporting remain available in core alone.

### Changed

- Refresh documentation rendering and spelling tools to KaTeX 0.18.7 and
  CSpell 10.3.0.

### Fixed

- Block releases when built package descriptions fail the PyPI renderer or lose
  the logo and workflow images.
- Use the patched TOML parser in documentation linting.
- Keep the package README logo as an image when generating the PyPI description,
  rather than exposing its HTML as an indented code block.

## [0.16.0] - 2026-09-16

InvarLock brings native execution, captured evaluator records and bounded judge
scoring into the same `evaluate`, `verify` and `report` workflow. This update also
adds hosted-service comparisons, clearer reports and new retained references,
while strengthening evidence verification, runtime isolation and release checks.

### Added

#### Evaluation and integrations

- **Three built-in scorers:** exact match, normalized NLL and `judge` work through
  native run/import and supported captured-evaluator profiles. Captured SDK
  helpers preserve source identities, explicit task-text projections, typed
  likelihood facts, multiple metrics, slices and recorded-score provenance.
  Deterministic extensions cover normalized matching, numeric tolerance,
  structured fields, whole-document `json_exact` and token F1.
- **Bounded judging:** native judging retains authenticated runtime answers;
  frozen-answer workflows collect bounded new ratings through the optional
  `invarlock-inspect-judge[inspect]` package or import retained calls offline.
  Plans bind rubrics, independent units, reasoning settings, optional per-case
  references and collection budgets. References are not exposed to the evaluated
  model. Interrupted collection resumes the original answers and admitted trials;
  exhausted storage produces an explicit insufficient-evidence result.
- **Judge handoff:** offline preflight, replay, recipient-policy verification and
  a separate Ed25519 verification receipt bind the result, policy and verifier
  identity. A packaged `--init --example native-judge` starter and bounded
  answer-capture example cover setup and retained-call import. Verification and
  reporting require no provider calls.
- **Evidence sets:** recipients can require deterministic and judge checks over
  the same frozen answers, with independent component verification and a shared
  report. Composition preserves each component's statistical meaning and provides
  no joint confidence guarantee.
- **Captured evidence:** optional signing, independent run/request/policy/signer
  pins and arithmetic replay accompany explicit unsigned local evaluation.
  Complete-run and planned-case pins reject changed inputs, shared omissions
  and changed references. Native runtime provenance and supplied observations
  retain different assurance claims.
- **Integration examples:** classification, extraction and recorded-score
  onboarding; real local-model Inspect, Harness and Promptfoo rehearsals; and
  a ModelKit handoff with package/content identity checks, independent replay
  and optional complete-request binding. Repackaging cannot override recipient
  expectations.

#### Hosted services and retained references

- **Service requalification:** captured service identities bind observed
  configuration, harness and observation windows without asserting hidden model
  weights. Bounded HTTP capture and an installed-wheel handoff support declared
  text-completion profiles. Fresh collection is required for each recheck;
  verifying historical evidence does not measure the current service.
- **Task outcomes:** a fixed example retains resulting files and executable check
  results for review alongside the completion message. It demonstrates outcome
  capture without qualifying arbitrary coding agents.
- **Real comparison references:** two distinct Mistral 7B checkpoints provide
  400-pair likelihood and local HTTP comparisons with signed evidence and
  independent replay. The likelihood policy rejects; the HTTP policy passes
  without an absolute quality floor. A six-case Harness likelihood reference
  establishes same-model integration conformance. None establishes broad model
  quality or external-provider qualification.
- **K2 references:** a complete 4,000-pair routing reference preserves its recorded
  regression. Corrected 480-trial judge pilots and the original incomplete pilot
  remain retained with their insufficient-evidence outcomes. The held-out
  reference retains all 10,260 Luna xHigh ratings, offline verification and a
  reference-label comparison with disagreements and provenance. Both frozen
  held-out policies pass; label agreement does not establish general judge
  accuracy. Reference replay accepts explicit archive byte limits.
  Current reference bundles and review records use v2 formats with neutral
  reference-label fields. An offline upgrade preserves frozen study inputs and
  original archive verification; replay summaries retain recorded label sources.
- **Qualification tooling:** a five-model K2 campaign harness binds immutable
  pairs, workflow cases and bounded capture. Image preparation and CPU probes
  retain dependency and security findings. Candidate configurations remain
  unqualified until their actual runtime and GPU gates pass; these captured
  references add no native K2 runtime qualification claim.

### Changed

- Repository README links follow the selected branch or tag; package descriptions
  pin documentation, examples and images to the package release version.

#### Reports, commands and capacity

- **Reports:** policy decisions, model/service identities, baseline/subject
  changes, uncertainty and numeric requirements lead the presentation. HTML
  includes a complete result overview, accessible metric/scope tabs, direct links,
  a Show all view, mobile layouts, dark mode and complete print output. HTML,
  Markdown and terminal reports share comparison grouping; exact-match counts,
  missing results, absolute floors and judge completeness/precision checks remain
  visible. The logo and report assets work offline.
- **Command experience:** output distinguishes publication, recorded policy
  results and independent verification while preserving exit codes. Grouped help
  and reusable run-mode runtime profiles expose effective settings during
  preflight; profiles do not select policy or authorize signers. Reporting
  preserves evidence bytes and does not replace recipient verification.
- **Captured capacity:** comparisons support up to 50,000 planned cases, with
  separate 128 MiB input and 384 MiB complete-evidence limits. A caller-owned
  default budget of 102,400,000 bootstrap draws bounds combined metric/slice
  work and can be explicitly overridden without changing signed policy. Early
  admission checks and bounded diagnostics reject oversized work; incremental
  canonical encoding reduces allocations without changing digests. Native
  runtime schedules retain their separate limits.

#### CI, packaging and documentation

- **CI execution:** four disjoint Python 3.13 coverage groups run concurrently,
  with duplicate behavior runs removed and all existing coverage thresholds
  preserved. Python 3.12 remains a separate gate. The 50,000-record recipient
  check runs without tracing; the 12,000-record case remains under coverage.
  Bounded local parallelism, retained test timings, lock-aware caches and
  cancellation of obsolete runs support faster feedback.
- **Release checks:** local, candidate and published-wheel gates share isolated
  core consumers for exact match, NLL and judge before optional packages are
  installed. All six distributions participate in coordinated validation;
  security analysis includes all five add-in source trees. Dependency updates
  coordinate the root manifest and uv lock with separately checked workflow
  locks. Pre-commit covers all pull requests and docs build once per docs job.
- **Documentation:** the README, workflow diagram and docs landing page now lead
  with runnable tasks and supported integration routes. Page openers render
  consistently on GitHub and the documentation site. Guides, API references,
  assurance notes, security guidance and third-party notices describe the current
  contracts. Assurance guidance distinguishes native, captured and judge decision
  rules, acceptance requirements and evidence-set limits; receipt examples include
  required independent anchors and separate authenticity from the signed verdict.
  Guides and API references scope pairing, signatures, observation attachments and
  verification helpers by evidence family. Policy-engine examples state their
  supported recipient-policy subset separately from full acceptance verification.
  Example guides explain their audience, setup and expected outputs, distinguish
  offline fixtures from live model runs, and clarify intentional policy failures.
  Production release publication updates
  tagged docs, `latest` and `stable`; TestPyPI and bootstrap runs cannot do so.

### Removed

- **Public inference extras:** the core `hf` and vision-text `runtime` extras
  are replaced by maintained runtime images and source-checkout dependency
  groups. Bootstrap the verified runtime wheelhouse before `uv sync --group hf`;
  development and CI tooling extras no longer install PEFT or TorchAO. The
  lightweight core install remains unchanged.
- **Separate captured command and contracts:** use captured v2 requests through
  `evaluate`, directory packs through `verify` and `report`, and the
  `invarlock.engine` SDK in place of the separate captured-comparison namespace
  and monolithic project/evidence contracts. Recreate affected captured evidence
  from reviewed source records and independently approve its new run/request
  pins; there is no automatic legacy conversion. Native v1 packs, native v1/v2
  receipts and the v0.13 compatibility covenant remain unchanged.

### Fixed

#### Verification and publication

- **Identity and input checks:** reject contradictory request tasks, schedules,
  provider capabilities and evaluation-source identities; changed modes during
  loading; and run-only options on import. Captured imports, artifact attestation
  and reference replay reject oversized, replaced or non-regular inputs.
- **Judge preflight:** keep text and JSON output consistent for captured and
  hosted inputs, including the maximum planned attempt count.
- **Judge integrity:** reject reused Inspect provider response IDs across retained
  segments and resumed collection, rating text contradicted by a provider refusal,
  tool call or non-assistant role, overlapping workspaces, changed runtime or
  artifact identities, underfunded plans and missing native capture. Configured
  hosted calls explicitly select and validate standard processing and reject
  inherited safety identifiers. Historical requests and signed evidence retain
  their original replay semantics.
- **Safe output and cleanup:** publish receipts, reports, qualification results
  and runtime sidecars through private staging and retained descriptors, rejecting
  source/parent substitution without overwriting competing files. Close owned
  files, streams and runtime resources even after setup or cleanup errors. Escape
  hostile dynamic labels and control characters across terminal and XML output;
  preserve JSON error mode, literal error details and scorer-specific units.
- **Evaluator semantics:** preserve valid Promptfoo responses after quality-check
  failures while rejecting conflicting execution status. Current Inspect, five
  batch and eleven scalar qualification profiles bind literal input domains,
  native settings and complete environments, covering normalization boundaries
  without rewriting historical qualification authority or evidence.

#### Runtime and dependency safeguards

- **Release packaging:** include and validate the license text in every add-in
  wheel and source distribution. Offline review bundles inventory nested add-ins,
  require adjacent Sigstore sidecars, reject unlisted or linked files, and use
  the independently supplied signing-certificate identity. Runtime qualification
  guides state the canary key lifecycle and all enforced reuse conditions.
- **Runtime safety:** validate safetensors shard paths and storage before native
  loading. Real-container checks cover network isolation, read-only inputs, key
  separation, limits, interruption and cleanup, including outputs owned by a
  different numeric user. Failed execution cannot publish completed evidence.
- **Build readiness:** restore current evaluator Docker build inputs and remove
  obsolete allowlist paths; reject OS metadata in distributions. K2 preparation
  authenticates bootstrap wheels and core metadata, verifies bounded JIT loading
  and complete Expat package identities, and removes unused GLib and obsolete
  bootstrap packages. Candidate checks include full H100 devices alongside H200,
  reject root execution and enforce host limits. Unresolved security findings
  still block readiness.
- **Dependency auditing:** update affected tooling and remove unused NLTK/ROUGE
  exposure from restricted evaluator images while retaining authenticated upstream
  audit inputs. Maintained HF environments use an authenticated, deterministic
  `accelerate==1.14.0+invarlock.1` wheel that hardens checkpoint loading and
  replaces the temporary Accelerate exception. Audits bind the derived wheel,
  exact locks and installed payload, retain raw upstream findings and reject
  new advisories or changed artifacts. Pinned policy-engine installation retries
  preserve artifact checksum validation.

## [0.15.0] - 2026-08-16

This release extends the v0.14 evaluator-neutral qualification and recipient
handoff with independently replayable deployment evidence and stricter release
assurance. Comparison-report v3 adds minimum-side accuracy to the bounded
acceptance policy; retained current-model journeys authenticate evaluator,
runtime, artifact, and conversion provenance across BF16, GGUF, QAT, and OCI
deployments; and clean-consumer candidate-wheel replay verifies every retained
public evidence pack and evaluator transaction before release. A bounded SPDX
3.0.1 AI observation example
demonstrates external metadata cross-binding without expanding core contracts
or allowing observation-only results to drive acceptance.

### Added

- Added a bounded CPU-only SPDX 3.0.1 AI observation example that preserves
  exact canonical source bytes, cross-binds the declared package SHA-256 to a
  canonical GGUF identity, and records unperformed official schema and
  OWL/SHACL validation as `not_evaluated` without changing core contracts or
  acceptance semantics.
- Added a clean-consumer release-reference journey that reauthenticates the
  retained Qwen3.8 27B signed evidence with the isolated candidate wheel,
  issues an independent receipt, and requires deterministic report rendering.
- Added a signed Qwen3.8 27B deployment journey that compares one pinned BF16
  Transformers checkpoint with its source-derived Q5_K_M GGUF under separate
  immutable runtime images and the frozen balanced 400-record MMLU-Pro policy.
  Its published evidence records 63.0% baseline accuracy, 64.5% subject
  accuracy, and a 95% paired interval from -0.74 to 3.75 percentage points
  under an independently signed passing receipt.
- Added a signed Qwen3.5 9B deployment journey that compares one pinned BF16
  Transformers text-causal component with its source-derived Q5_K_M GGUF under
  separate immutable runtime images and the balanced 400-record MMLU-Pro
  policy. Its published evidence records 53.0% baseline accuracy, 54.75%
  subject accuracy, and a 95% paired interval from -0.83 to 4.32 percentage
  points under an independently signed passing receipt.
- Added an independent-family Ministral 3 8B deployment canary under the same
  frozen 400-record policy. Its published evidence records 44.75% BF16
  accuracy, 45.25% Q5_K_M accuracy, and a 95% paired interval from -1.12 to
  2.12 percentage points under an independently signed passing receipt.
- Added authenticated text-only Transformers scoring for checkpoints that
  register through the image-text auto-model mapping, while retaining offline
  loading, safetensors binding, and strict tensor validation. This enables the
  text component of multimodal-backed checkpoints such as Ministral 3 without
  broadening the request to image inputs.
- Added a five-minute CPU-only wheel-user workflow that verifies retained
  signed evidence, issues a fresh verifier receipt, renders HTML, and runs from
  versioned example files outside the installed package.
- Added an exact-match `minimum_side_accuracy` policy control and a versioned
  comparison-report v3 field that records both side results.
- Added retained signed OCI transactions for Qwen3.5 9B through LM Evaluation
  Harness and Inspect AI, plus a Gemma 4 12B instruction-to-QAT transaction
  through LM Evaluation Harness. Each package includes 400 paired
  MMLU-Pro records, native evaluator provenance, an independently signed
  verification receipt, policy, and builder-signed image attestation. The two
  Qwen3.5 evaluators agree exactly, while the Qwen3.5 and Gemma transformations
  remain integrity-valid policy rejections under their declared regression
  floor rather than being presented as passing deployments.
- Added reproducible CPU verification-time, report-rendering-time, and retained
  artifact-size measurements for the current-model signed transactions.
- Added a retained cross-evaluator comparison that confirms the shared ordered
  Qwen3.5 schedule and exact native agreement across all 800 baseline and
  subject records without creating a second acceptance verdict.
- Added an example-layer evaluator transaction framework with source-specific
  native adapters, source-bound image construction, caller-owned signing and
  trust inputs, and cleanup of temporary container images.
- Added a standalone protected CI deployment-consumer fixture that
  reauthenticates the retained Inspect AI receipt against separately supplied
  recipient anchors before an exact candidate can be deployed.
- Added a retained passing Inspect AI deployment-approval transaction for
  Qwen3.5 0.8B over a deterministic, tokenizer-qualified 400-record LAMBADA
  corpus with independently pinned source, selection, policy, and trust anchors.
- Added one bounded examples-layer command runner with timeout, output-limit,
  cleanup, and nonzero-exit handling across maintained integration commands.
- Added an optional `expected-request-digest` input to the composite evidence
  gate so GGUF consumers can supply the independently approved normalized
  request identity required by current llama.cpp evidence.

### Changed

- Expanded release preflight from one designated Qwen3.8 reference journey to
  fresh full verification and deterministic rendering of all seven retained
  public evidence packs and all four evaluator-qualification transactions
  through the isolated candidate wheel. Historical packs and checked-in
  receipts remain immutable; declared passing and integrity-valid rejected
  policy outcomes must remain exact; and the compatibility replay does not
  rerun model or evaluator inference or conversion.
- Changed distribution validation to install and exercise the core wheel,
  wheel-user quickstart, and standalone deployment consumer before optional
  add-ins are installed, preserving a genuine core-only release path.
- Migrated the compact Hugging Face, PEFT, TorchAO, llama.cpp, evaluator, and
  OpenAI Evals examples from Qwen3 0.6B to revision-pinned Qwen3.5 0.8B. The
  TensorRT-LLM 1.2.1 showcase remains an explicitly scoped Qwen3 compatibility
  fixture because that runtime does not provide a Qwen3.5 adapter.
- Kept generic receipt signing role-neutral while high-assurance evaluator
  transactions continue to require separate evidence, verifier, and builder
  keys.
- Preserved previously released evidence under its original comparison-report
  v1/v2 contract identities, while current acceptance envelopes bind
  comparison-report v3.
- Preserved retained OCI build attestations in their original signed format;
  current transaction writers emit only the evaluator-named format while the
  offline verifier strictly reads both versions.
- Distinguished current-model native signed transactions from the wider
  102-record shared-output qualification matrix, with adapter support, replay
  authority, model-family portability, signed corpus, and signed-journey record
  count reported independently.
- Kept evaluator-specific SDKs, parsers, launchers, and image-build logic in the
  example layer; the installed engine continues to expose evaluator-neutral
  qualification and runtime-import contracts.
- Refreshed hash-pinned runtime and workflow dependencies, including the
  cryptography security baseline used by signed evidence and receipt paths,
  Ruff 0.16.2, PEFT 0.20.0, and TorchAO 0.18.0.
- Reframed the public project overview around independently replayable signed
  evaluation evidence, with a clear decision boundary and assurance limits plus
  a retained proof map connecting evaluator output, qualification, evidence,
  receipts, attestations, and runnable integrations.
- Expanded documentation checks to discover every tracked Markdown file and
  reject machine-specific paths, credential-like values, and review-process
  wording before publication.
- Raised aggregate and per-module statement and branch coverage requirements to
  95% across the engine, add-ins, qualification and release tooling, maintained
  examples, and repository checks.

### Removed

- Removed the superseded prospective Ministral Q8_0-to-Q4_K_M comparison from
  the public-evidence inventory after the stronger retained Ministral 3 8B
  BF16-to-Q5_K_M deployment transaction replaced that uncreated target.

### Fixed

- Updated built-wheel and hosted-wheel release smokes to consume the retained
  deployment-approval transaction at its current package path.
- Separated llama.cpp prompt batching and CPU thread controls from InvarLock's
  record batch size, and bound those backend controls into the closed GGUF
  runtime request profile while preserving verification of previously signed
  GGUF profiles.
- Bound temporary container tags and worker cleanup to immutable engine IDs,
  preserved no-follow validation for caller-owned key and workspace paths,
  and removed partial streamed output after bounded command failures.
- Bounded container-engine inspection and control output, rejected symlinked
  worker inputs, and limited runtime-side evidence loading to size-bounded
  regular files.
- Required deployment-approval inputs to bind the verifier trust-profile digest
  or its explicit absence, and required both successful receipt verification
  and an explicit policy-pass verdict before approval.

## [0.14.0] - 2026-07-27

This release extends the v0.13 signed evaluation engine with evaluator-neutral
qualification and recipient-controlled acceptance handoff. JSON, CLI, and
Python adapter contracts retain authenticated per-record evidence from
open-source or proprietary evaluators; unsupported judge or aggregate-only
inputs remain observation-only and cannot drive a recomputed verdict. A
canonical in-toto/DSSE acceptance envelope, OPA/Rego and CUE conformance
fixtures, and a clean-checkout v0.13 compatibility corpus make the handoff
independently consumable while preserving verifier-owned evidence replay.

### Added

- Added a canonical InvarLock acceptance predicate in an in-toto Statement and
  DSSE envelope, recipient-controlled verification policy, and a deterministic
  offline artifact-delivery handoff with a committed golden package.
- Added the permanent v0.13 verification and dossier-ingestion compatibility
  covenant plus a release-blocking clean-checkout corpus.
- Added evaluator-neutral JSON qualification contracts, a companion CLI and
  Python API for open-source or proprietary adapters, maintained source-pinned
  upstream profiles with retained executions, authoritative per-record import
  replays from a pinned model evaluation, and an observation-only boundary for
  evidence that cannot support deterministic verdict recomputation.
- Added standalone OPA/Rego and CUE acceptance-policy interoperability with
  positive, policy-rejected, tampered-subject, untrusted-signer, stale-evidence,
  and unsupported-contract conformance fixtures.

### Changed

- Described acceptance envelopes as standards-shaped in-toto/DSSE transport
  that standalone policy engines can consume through an authenticated
  projection; the dedicated verifier continues to own full evidence replay.
- Documented import mode as the authenticated per-record evaluator boundary:
  aggregate-only and unsupported external-judge results remain fail-closed.
- Refreshed the maintained Python, documentation, and GitHub Actions dependency
  baselines, including Ruff 0.16.0, mypy 2.3.0, GitHub CodeQL Action 4.37.3,
  and OpenSSF Scorecard Action 2.4.4, together with their hash-pinned workflow
  locks. Direct declaration-to-lock parity coverage prevents automation from
  silently exercising versions outside the repository's declared constraints.

### Removed

- Removed the ambiguous handoff role label from examples and fixtures; explicit
  evaluation operator, evidence signer, technical verifier, envelope signer,
  and artifact recipient roles now identify each responsibility.

### Fixed

- Hardened recipient acceptance policy so the envelope signer and technical
  receipt verifier require separate recipient-controlled trust records,
  duplicate identity/fingerprint pairs are invalid regardless of order or
  status, and each authenticated signer must match exactly one record.
- Separated envelope freshness from receipt-authenticated evidence freshness,
  preventing a new envelope from renewing old evidence and rejecting missing
  authoritative evidence timestamps when an evidence-age limit is required.
- Preserved and authenticated the exact supplied v0.13 receipt bytes, including
  valid non-canonical JSON formatting, without manufacturing a historical
  receipt timestamp during wrapping.

## [0.13.0] - 2026-07-21

This release provides one paired model release-regression evaluation. A closed
request authenticates the baseline and subject artifacts,
dataset, providers, runtimes, policy, metric or deterministic scorer, execution
mode, and evidence destination. `invarlock evaluate request.yaml` executes or
imports both sides over one deterministic schedule, publishes a canonical
signed evidence bundle, and records the paired policy result. `invarlock verify
evidence/` replays that bundle against independently supplied trust anchors,
while `invarlock report evidence/` renders the signer-authenticated comparison
from the same canonical JSON.

### Added

- Added one closed evaluation request that authenticates the baseline, subject,
  dataset, runtime providers, policy, selected metric or scorer, execution mode,
  and evidence destination. Digest-pinned JSONL input now produces stable record
  identities and one immutable paired schedule shared by both sides.
- Added paired exact-match regression statistics covering regressions,
  improvements, an exact two-sided McNemar probability, and a paired Newcombe
  95% effect-size interval. Normalized negative log-likelihood per expected
  UTF-8 byte uses a paired schedule-resampling interval, with the perplexity
  ratio as a verifier-derived likelihood interpretation when tokenizer
  contracts are comparable.
- Added a bounded deterministic scorer extension whose per-record results remain
  subject to verifier-owned aggregation, confidence intervals, policy, and
  verdict calculation.
- Added canonical evidence bundles with typed provider and runtime identities,
  paired records, observations, inventories, checksums, and Ed25519 signatures.
  Separately signed receipts and verifier-owned trust profiles bind the caller's
  artifacts, schedule, policy, runtime, evidence signer, and verifier anchors.
- Added execution-free preflight, isolated host-to-OCI run mode, and the
  `invarlock.engine` embedding facade. The accepted, rejected, and tamper
  examples now execute from a clean Git export with every required fixture
  tracked.
- Added maintained ecosystem journeys for Hugging Face text and vision-text
  checkpoints, PEFT LoRA, TorchAO INT8 materialization, GGUF/llama.cpp, LM
  Evaluation Harness, and TensorRT-LLM. Each journey obtains or creates its real
  artifacts and preserves the upstream operation or runtime boundary while
  completing the same exact-source evaluation, independent verification, and
  report transaction. The text and transformation journeys use pinned
  Qwen3-0.6B-family artifacts across direct checkpoint scoring, adapter merge,
  weight-only quantization, GGUF execution, harness import, and BF16-to-FP8
  TensorRT engine conversion. The vision-text journey compares pinned Qwen2-VL
  2B and 7B checkpoints on a small authenticated image fixture. The offline
  handoff journey covers accepted evidence, a valid policy failure, and byte
  tampering without model downloads.

### Changed

- Unified executed and imported comparisons under `invarlock evaluate`,
  `invarlock verify`, and `invarlock report`, with one canonical publication and
  independent-verification transaction.
- GGUF/llama.cpp, TensorRT-LLM, and Hugging Face vision-text ship as coordinated
  first-party optional distributions; Hugging Face Transformers remains the
  built-in text-causal provider. All use the same request, schedule, evidence,
  verification, and reporting contracts.
- Moved spectral, random-matrix, and variance calculations to the optional
  `invarlock-diagnostics` package. Their canonical outputs can be authenticated
  as observations but do not participate in acceptance.
- Documentation, diagrams, packaged contracts, workflows, examples, and public
  evidence use the closed transaction. The public index contains only
  `invarlock/evidence-pack-v1` comparisons qualified on balanced,
  pinned 400-record MMLU-Pro or MMMU-Pro schedules, with independent signed
  receipts and a checked-in, hash-pinned suite manifest. The indexed entries
  span Hugging Face text and vision-text execution plus TensorRT-LLM runtime
  qualification; comparisons without current large-sample evidence use the
  explicit **Evidence not yet created** state.
- Bound source archives, core and add-in wheels, runtime images, signed
  canaries, published artifacts, and final receipts in one reproducible release
  qualification flow, with isolated suite data, at least 90% aggregate branch
  coverage across runtime, example, qualification, release, check, and security
  Python code, together with the same branch floor and a combined-coverage
  ratchet for every branch-bearing maintained module.
- Aligned the x86_64 CUDA and vision-text runtimes on CUDA 12.6, Torch 2.13,
  and the matching TorchVision release, removing the older CUDA-only Torch and
  Setuptools security exceptions while retaining broad H100/H200 driver
  compatibility. The indexed 400-record Mistral 7B text and Qwen2-VL
  vision-text comparisons were requalified and independently verified against
  the resulting runtime images.
- Consolidated bounded native-process communication across GGUF and
  TensorRT-LLM and introduced a repository-wide complexity ceiling for core,
  add-in, example, and maintenance Python code.

### Removed

- Removed catalog and calibration command families, built-in model editing,
  training and quantization commands, the custom observability stack, and
  duplicate report formats.
- Removed built-in masked-LM and sequence-to-sequence execution support.
  External transformation systems provide authenticated artifacts and receipts;
  bounded vision-text execution remains an optional package.

### Fixed

- Hardened trust profiles, policies, keys, checkpoint trees, provider resources,
  evidence publication, and receipt replay with bounded descriptor-anchored
  reads, immutable snapshots, and rejection of symlink or path substitution.
- Hardened Hugging Face loading against corrupt or incompletely bound
  safetensors and unauthenticated live parameters while preserving validated
  canonical layouts, storage-proven tied weights, explicit runtime-added
  quantization defaults, one-to-one native checkpoint renames, and narrowly
  audited non-executing auxiliary weights. Authenticated Qwen 3.5 and 3.6 BF16
  materialization now accepts only their native model/configuration classes,
  declared BF16 runtime state, and the exact documented Qwen 3.5 mixed-storage
  inventory; partial or additional casts and quantized runtime state fail
  closed.
- Hardened GGUF and TensorRT-LLM readiness so authenticated models, executables,
  static engine layouts, tokenizer contracts, immutable images, and configured
  resource bounds are checked before native execution. Runner protocol, engine
  loadability, and GPU behavior then fail closed inside the isolated runtime.
  GGUF verification also requires an independently approved normalized-request
  digest and reconciles its artifact, backend, and execution settings with the
  authenticated provider receipt.
- Made container and native-process cancellation terminate late-identified
  containers and whole process groups, including descendants that retain pipe
  descriptors after their launcher exits.
- Fixed worker-unreadable artifact and support mounts to fail on the host with
  an actionable diagnostic before container launch instead of an opaque runtime
  authentication error.
- Fixed release qualification so source, runtime images, signed canaries,
  rendered packs, verification receipts, and published archive digests remain
  bound to the same candidate. The protected tag run now builds and attests one
  authoritative ten-archive distribution set recorded in a single digest
  ledger. A non-publishing branch dispatch exercises the same Linux release
  gates before a tag exists. Manual TestPyPI or PyPI publication authenticates
  and reuses the exact tag-run artifact instead of rebuilding it; TestPyPI
  remains an optional smoke rather than a production prerequisite. Coordinated
  core and add-in distributions publish through separate project-scoped trusted
  identities, including a bounded first-publication sequence for package indexes
  that limit pending projects, then pass ledger-wide hosted-artifact verification
  and a clean hosted-wheel install smoke. Interrupted multi-project publication
  is safely resumable: already hosted files must match the candidate ledger
  byte-for-byte before they can be skipped, while missing files remain
  publishable. Diagnostic uploads now remain available after their own gate
  runs without adding misleading failures when an earlier release gate stops
  the job. Attestation write access and its OIDC token are confined to a short
  tag-only job after the read-only build job validates and uploads the
  digest-bound archive set. PyPI identity tokens are confined to minimal
  environment-gated jobs that consume previously validated per-project
  archives and do not execute candidate Python code. Clean-export and
  isolated-install
  safeguards prevent ignored local fixtures or source-path imports from
  producing a false green result.
- Updated maintained dependency locks to use patched CPU and CUDA packages.
  The LM Evaluation Harness image now derives a deterministic cache-free wheel
  from an authenticated upstream wheel, rejects response-cache use explicitly,
  and excludes the vulnerable, unused `sqlitedict` dependency. The dependency
  audit allowlist is empty. Pull-request, tag, and release workflows audit the
  authoritative locks and retain their reports even when a finding blocks the
  run. Full-history secret scanning recognizes only the intended digest and
  key-type metadata fields while still detecting unrelated credentials in the
  same file.
- Made trust-boundary and TensorRT-LLM examples use fresh private workspaces and
  least-privilege runtime ownership instead of deleting fixed output paths or
  granting world-writable permissions.

## [0.12.1] - 2026-07-05

### Added

- Added stock-clean attention guard-value control evidence for the Mistral 7B
  guard-value demo package.

### Changed

- Updated guard-value scenario contracts so targeted spectral, RMT, and
  variance/VE probes are required detections while FP8 stress remains
  informational historical context.
- Refined docs asset configuration for MathJax loading and documentation
  focus/selection styling.
- Updated markdownlint-cli2 to 0.23.0 for docs linting.

### Removed

- Removed the retired attention guard-value control report and references from
  the current public evidence package.

### Fixed

- Fixed strict verification handling for `must_detect` guard-value probe
  reports and added coverage for targeted guard-value verdict scenarios.

## [0.12.0] - 2026-06-30

### Added

- Added knowledge/self-edit evidence metadata, public documentation, and
  report/provenance coverage for self-edit workflows.
- Added LoRA, full fine-tune, and magnitude-prune integration lanes, including
  generated evidence-pack lane support and tiny public BYOE smoke entrypoints.
- Added a training evidence campaign surface for PEFT LoRA merge and full
  fine-tune runs with checkpoint references, runtime manifests, verification
  summaries, and hash inventories.
- Added model-editing evidence-bundle manifests, verification summaries, and
  training-matrix planning artifacts for release review.
- Added CUDA 12.8 runtime backend compatibility evidence for bitsandbytes,
  GPTQModel, HQQ, Quanto, TorchAO, and compressed-tensors lanes.
- Added attention-backend compatibility evidence covering FA2-unavailable
  eager execution behavior.
- Added evidence-pack lifecycle stress/resume evidence and larger-model
  validation findings as summarized public evidence classes.
- Added larger-model published-basis evidence and presets for Gemma 4 31B,
  Qwen3.5 27B scoped, Qwen3.6 27B scoped, and GPT-OSS 20B.
- Added catalog and support-matrix entries for modern model families, including
  updated published-basis distinctions for Gemma, Qwen, and GPT-OSS lanes.
- Added a Qwen linear-MoE causal adapter spec and tests for Qwen MoE model
  routing.
- Added scheduled full-history secret scanning and expanded supply-chain PR
  scan coverage for release and dependency validation.

### Changed

- Synced the post-`v0.11.0` integration branch and optimized release workflow
  maintenance so the next release branch starts from current CI and evidence
  workflow state.
- Reworked public evidence category naming around runtime backend
  compatibility, attention-backend behavior, lifecycle stress, and larger-model
  validation findings.
- Reorganized the model family catalog and support matrix to better reflect
  current adapter support, catalog candidates, and published-basis evidence.
- Expanded public evidence audits and packaged public evidence synchronization
  for the new training, backend compatibility, lifecycle, and larger-model
  evidence classes.
- Improved evidence-pack queue/task tooling for model creation, scheduling,
  preflight validation, task serialization, runtime checks, and failure
  classification.
- Updated evidence-pack docs and public run examples to use repo-relative
  artifact wording and avoid environment-specific execution details.
- Consolidated MkDocs JavaScript and stylesheet overrides under
  `docs/assets/`.
- Updated workflow and development dependency pins, including Ruff,
  actions/cache, actions/checkout, actions/setup-python, and
  actions/attest-build-provenance, and refreshed the affected workflow lock
  files and contract tests.

### Removed

- Removed the legacy Qwen14 sentinel script/test entrypoints after replacing
  that coverage with the model-evidence sweep and catalog-driven validation
  paths.

### Fixed

- Fixed evidence-pack reusable baseline schedules and validation harness gaps
  that could make release-review evidence runs less representative.
- Fixed generated LoRA and fine-tune evidence-pack parity, including edit
  metadata propagation and strict verification coverage.
- Fixed training evidence campaign validation so generated LoRA/full fine-tune
  reports, manifests, and hashes verify consistently.
- Fixed model-catalog smoke materialization for VQAv2 and materialized evidence
  lanes with preset overrides.
- Fixed verifier failure classification for larger-model catalog evidence so
  failed, negative, and compatibility findings are reported distinctly.
- Fixed snapshot reload fallback behavior for large HF model lanes without
  retrying an already-failed snapshot restore path.
- Fixed public evidence catalog consistency, support-matrix synchronization,
  and packaged public evidence indexes after larger-model evidence updates.
- Fixed dependency workflow contract drift after the merged workflow/action
  updates and increased the supply-chain PR scan timeout to allow advanced
  dependency setup to complete.

## [0.11.0] - 2026-06-16

### Added

- Added restrained InvarLock branding and version metadata to
  Markdown/HTML reports and evidence-pack verdict summaries while keeping JSON
  reports, manifests, and signed metadata machine-stable.
- Added first-class baseline-relative guard warnings in reports and verification,
  including strict warning-policy handling so users can treat guard movement as
  advisory by default or fail verification when warnings are present.
- Added published guard-value evidence for Mistral 7B with clean reruns covering
  spectral, RMT, and variance/VE guard movement, plus scenario-backed PM-only
  versus PM+guards comparison artifacts.
- Added modern published-basis evidence for expanded dense causal model
  families, including Mistral/Ministral, Qwen2/Qwen2.5/Qwen3/Qwen3.5,
  Granite 4.1, DeepSeek R1 Qwen variants, Phi-4, SmolLM3, TinyLlama,
  OLMo 2, OpenLLaMA, and Falcon lanes.
- Added published-basis coverage for additional architecture families,
  including FLAN-T5 seq2seq, OLMoE, Mixtral, Qwen3 30B-A3B MoE, Qwen3.5 4B
  image-text, Gemma 4 E2B image-text, Gemma 4 E4B image-text, Gemma 4 12B
  image-text, and Gemma 4 26B-A4B image-text MoE evidence lanes.
- Added public VQAv2 materialization support, scarce vision-text evidence
  window splitting, multimodal replay preservation, and processor digest
  evidence for image-text model runs.
- Added a public image-text published-basis adequacy gate requiring measured
  accuracy, enough final examples, and concise answer-shaped generations when
  prediction records are embedded.
- Added JSON-answer extraction for `vision_text` evaluation so public VQA runs
  can prompt models for `{"answer": "..."}` structured output without breaking
  exact-answer scoring.
- Added a renderer-neutral report outline view model that groups modern
  evaluation evidence into decision, primary-metric, policy-gate, guard-signal,
  benchmark-comparison, provenance, and appendix sections before renderer work.
- Added seq2seq evidence-run support for FLAN-T5, including label preservation,
  shuffled split handling, T5 guard targets, and calibration preview labels.
- Added GPU execution profiles for model evidence, including preset overrides,
  remote-code opt-in propagation, launch preflight checks, and warnings for
  underprovisioned MoE models.
- Added an offline model-candidate compatibility audit to `contracts-check` so
  named lanes and catalog candidates must have coherent adapter routes, presets,
  materialization metadata, and large-model loading hints before GPU launch.
- Added large-model and MoE memory controls for evidence runs, including
  memory-sensitive HF loads, bounded calibration windows, snapshot policy
  controls, container scratch cleanup, and safer cleanup between phases.
- Added Gemma 4 12B calibration configuration and documented gated/access
  requirements for Gemma candidate lanes.
- Added a time-boxed, issue-tracked `pip-audit` allowlist entry for the
  unfixed Torch `CVE-2025-3000` advisory affecting optional HF and advanced
  install surfaces.
- Added production identity assets for the README and external surfaces,
  including light/dark logo and mark variants, app icon, and favicons.

### Changed

- Tightened evidence-pack guard-value detection so published guard claims must
  be baseline-relative and scenario-backed rather than relying on guard signals
  that already appear in the no-edit baseline.
- Updated guard-value claim wording across evidence-pack docs, public evidence,
  and support-matrix surfaces to distinguish policy failures, guard warnings,
  and published guard-value proof.
- Updated evaluation-report HTML export to render directly from the shared
  report outline, including benchmark-comparison and guard-warning sections,
  instead of converting the historical Markdown body, and aligned report HTML
  colors with the site Ledger ink branding tokens.
- Updated evaluation-report HTML layout to use a flatter ledger-style document
  treatment with a sticky brand/theme row, light/dark toggle, and active-section
  highlighting in the left rail, and surfaced baseline identity in the summary
  and Decision sections.
- Updated support-matrix organization and evidence grouping so published-basis,
  experimental, multimodal, seq2seq, MoE, and blocked/access-gated lanes are
  easier to scan without adding a redundant grouping column, and normalized
  hardware wording for published evidence rows.
- Updated HF adapter support for newer model shapes, including resilient
  multimodal loader fallback, tokenizer remote-code propagation, ChatGLM layout
  and loader support, Falcon-H1/Falcon-Mamba projection classification, dense
  gate-up FFN classification, and Gemma 4 multimodal runtime extras.
- Raised the Hugging Face adapter Transformers floor for modern model support
  and refreshed optional Torch requirements to avoid `torch==2.12.0` while the
  current supply-chain advisory has no fixed upstream version.
- Centralized permissive-license model classification so support, calibration,
  public-evidence, and catalog checks draw from one audited model inventory.
- Updated adapter examples to reflect the newly published dense, multimodal,
  seq2seq, and MoE model shapes.
- Updated ordinary CI expectations so long GPU evidence sweeps are treated as
  manually dispatched model-evidence work instead of blocking the standard
  green-main gate.
- Updated public evidence packaging to use compact evaluation reports for large
  published-basis artifacts while retaining the evidence manifests, runtime
  manifests, model revisions, and provenance needed for audit.
- Updated installed-wheel public evidence packaging to ship a compact
  `published_basis_index.json` with hashes, sizes, lane coverage, and carrier
  policy instead of duplicating the full source-tree public evidence artifact
  corpus.
- Updated Qwen3.5 4B, Gemma 4 E2B, Gemma 4 E4B, Gemma 4 12B, and Gemma 4
  26B-A4B image-text evidence status to published basis after structured
  JSON-answer reruns passed the public VQAv2 quality floor with strict
  verification and no guard warnings.
- Updated model-evidence sweeps to use an explicit repo-visible Hugging Face
  cache by default so container GPU runs and revision capture inspect the same
  downloaded model snapshots.
- Aligned the Ruff 0.15.17 bump across the pre-commit hook and hashed workflow
  requirement locks.
- Updated Dependabot-managed CI action pins and README public-evidence notes
  alongside the refreshed packaged public-evidence index.
- Moved model-evidence lane execution, remote launches, evidence-pack direct
  front doors, status logs, summaries, retries, and artifact manifests onto a
  shared typed evidence-workflow layer while keeping shell scripts as thin
  process/worker dispatch entrypoints.
- Updated model-family lane routing to use a shared catalog/support-matrix route
  index that resolves presets and adapters from model task role, modality, and
  evidence metadata instead of rebuilding model-evidence-local override tables.
- Moved `evaluate` baseline, subject, and report-generation phases onto typed
  request/runtime helpers with explicit dependencies and a thinner command body.
- Moved `CoreRunner.execute` onto an explicit typed execution plan with named
  prepare, guard-preparation, edit, guard-collection, evaluation, and finalize
  phase owners.
- Updated report summaries, Markdown output, schema validation, and
  `report explain` to share primary-metric interpretation, honor configured
  acceptance ranges, and render accuracy deltas consistently in percentage
  points.
- Shared report-outline facts with Markdown reports and `report explain` so
  the Markdown, HTML, and CLI explain surfaces expose the same high-level
  decision, policy, and guard-signal facts before their detailed sections.
- Made `report explain --evaluation-report` explain the supplied
  `evaluation.report.json` directly so portable reviewer bundles no longer need
  linked raw baseline/subject run artifacts for the explain path.
- Updated README branding to the Ledger ink palette, including static
  GitHub/PyPI-compatible Shields badges and refreshed light/dark logo, mark,
  app-icon, and favicon assets synced from the current site brand surface.

### Removed

- Removed the broken scheduled full-CI trigger and scheduled GPU model-evidence
  sweep triggers; full verification remains available by manual dispatch,
  release supply-chain checks remain part of the release workflow, and
  model-evidence sweeps remain manually runnable.
- Removed the stale `tests/fuzzing` owner expectation from the active test-tree
  contract after the fuzzing surface was retired from the repo layout.
- Removed inactive hosted model checkpoints from active support, calibration,
  and public-evidence surfaces.

### Fixed

- Fixed exported HTML reports to use the packaged InvarLock bracket-and-signal
  mark instead of the temporary `IL` text fallback.
- Fixed exported HTML report rendering for summary status fallback, policy
  threshold wording, sticky navigation/active-section behavior, and empty table
  detail columns.
- Fixed the root README CI badge to use Shields' semantic status colors for
  passing/failing/default states instead of forcing the static brand accent.
- Fixed evidence-pack queue and GPU-runner stability issues, including memory
  helper resolution, container scratch cleanup, retry handling after interrupted
  evaluate phases, and host/container output publication paths.
- Fixed remote model-evidence branch sync for `work/...` branches by fetching
  the current branch ref explicitly before fast-forwarding the remote checkout.
- Fixed Mistral guard-demo manifests, run-log tracking, and public evidence
  scope notes so the published demo accurately identifies
  non-baseline-relative FP8 guard signals.
- Fixed Gemma/Qwen multimodal evaluation gates by using classification-count
  accuracy intervals, delta semantics for accuracy drift, paired multimodal
  window reporting, scarce-window split handling, and a public-basis absolute
  image-text quality floor.
- Fixed MoE and large-model guard/report behavior, including router warning
  handling, Qwen variance calibration bounds, and variance calibration
  truncation fallbacks.
- Fixed Gemma 4 26B evidence source provenance after publishing its MoE
  assurance basis.
- Fixed `adapter:auto` routing for named image-text Gemma/Qwen candidates and
  Marian/OPUS/MBART/Pegasus seq2seq model IDs.
- Fixed seq2seq evidence correctness for shuffled splits and preserved labels
  in paired evidence runs.
- Fixed GPTQModel compatibility with newer Transformers imports.
- Fixed typed-surface checking for tokenizer load kwargs attached to dataclass
  model profiles.
- Fixed local verification hygiene after the published-basis expansion by
  keeping test files under the repository size guideline and restoring coverage
  enforcement edge-path tests.
- Fixed the PR-time supply-chain scan to run `gitleaks` over pull request
  changed-file contents instead of timing out on repository-history scans;
  release scans still cover full-history secret scanning.
- Fixed PR supply-chain scans by raising `aiohttp`, `cryptography`, and
  security-tool `pip` floors, then refreshing workflow locks past vulnerable
  pins.
- Fixed `gitleaks` false positives for published evidence tokenizer digest
  fields by adding a narrow config allowlist used by PR and release scans.

## [0.10.0] - 2026-06-03

### Added

- Added evidence-pack artifact taxonomy and edit metadata sidecars so validation
  checkpoints, fault-injection fixtures, deployable optimized subjects, and
  evidence-only packs are labeled explicitly in scenarios, packaged evidence,
  and summary outputs.
- Added package-native evidence-pack report-assurance controls and release-review
  hardening so pack integrity strictness and nested report assurance are
  configured separately.
- Added backend-inventory, load-smoke, inference-smoke, memory-report, and
  deployable-sidecar validation contracts for optional quantized subject
  adapters.
- Added detached evidence-pack source snapshot support and a clean quant-runtime
  evidence path for optional quantized-subject runs.
- Added evidence-pack signer authentication via `--expected-fingerprint`, local
  trust stores, and verifier JSON `authenticity` states (`pinned`, `unpinned`,
  `mismatch`).
- Added signed public GPT-2 evidence pack fixtures, strict public GPT-2/BERT
  evidence reports, real tiny-GPT-2 quant and external magnitude-prune BYOE
  runs, checkpoint-reference artifact packages, non-quant BYOE examples, and
  caught-regression fixtures for guard and policy failures.
- Added `make public-evidence-audit` and CI coverage for classifying public
  evidence fixtures, verifying signed pack metadata, and enforcing evidence
  scope in packaged public evidence.
- Added public evidence walkthrough documentation with pinned evidence-pack
  verification commands and explicit integrity-versus-authenticity guidance.
- Added scripts inventory governance, architecture-fragmentation tracking, and
  guard fallback diagnostic checks so repository maintenance surfaces are
  classified and auditable.
- Added guard fault-injection seam documentation and regression coverage for
  spectral, RMT, variance, and fallback diagnostic paths.
- Added public contract stability documentation for report schemas,
  evidence-pack formats, verifier outputs, CLI stability classes, adapter
  support tiers, and the pre-1.0 package stability posture.
- Added optional `hf_torchao` adapter discovery for torchao int8 runtime
  quantization, including module maps for guard targeting and public adapter
  capability metadata, plus a runnable TorchAO integration example that proves
  the `hf_torchao` subject adapter path.
- Added optional `hf_hqq` adapter discovery for HQQ runtime quantization,
  including capability metadata, guard targeting, backend inventory, and a
  runnable HQQ integration example with host/off and CUDA/container strict
  lanes.
- Added optional `hf_quanto` adapter discovery for Quanto runtime
  quantization, including capability metadata, backend inventory, a narrow
  example-only CUDA runtime image, and a runnable Quanto integration example
  with host/off and CUDA/container strict lanes.
- Added optional `hf_ct` adapter discovery for compressed-tensors
  pre-quantized checkpoints, including capability metadata, backend inventory,
  and a narrow example-only CUDA runtime image smoke path.
- Added the root README evaluation and verification flow diagram as a versioned
  SVG asset.

### Changed

- Clarified plugin support tiers and public descriptions: built-in guards and
  adapters now expose support metadata, `quant_rtn` is described as an RTN
  dequantized weight-edit simulation, and the demo hello guard is registered as
  demo-only.
- Updated evidence-pack validation edits to use shared edit implementations,
  shared artifact saving, schema-aware `edit_metadata.json`, and metadata-aware
  artifact validation in both single-edit and batch-edit paths.
- Updated evaluate and evidence-pack command surfaces for separate baseline and
  subject adapters, deferred optional report rendering, canonical WikiText
  dataset identifiers, stale pack-staging report ignores, and Qwen14 sentinel
  cleanup guidance.
- Updated quantized adapter documentation and runtime image guidance around
  GPTQModel-backed GPTQ/AWQ loaders, platform-dependent BNB loading, and
  torchao runtime quantization.
- Updated quant runtime image builds to use portable build dependencies, a CUDA
  devel base, and a retained JIT toolchain for quantized adapter evidence paths.
- Expanded CUDA quant runtime-image smoke coverage across BNB, GPTQModel-backed
  GPTQ/AWQ, TorchAO, HQQ, Quanto, and compressed-tensors adapter families.
- Re-scoped grouped evidence evaluation to the simpler ungrouped path after
  remote timing showed no useful default speedup.
- Consolidated run-orchestrator execution helpers and reporting render/context
  modules to reduce re-export shims and one-helper-per-file fragmentation.
- Reorganized `scripts/` into maintained families (`checks`, `coverage`,
  `docs`, `security`, `smoke`, `model_evidence`) with an inventory manifest and
  a `make scripts-audit` gate.
- Refactored evidence-pack script helpers so queue state, validation state,
  edit implementations, edit metadata, artifact saving, artifact validation, and
  pack verification logic live in Python modules instead of brittle shell-only
  state handling.
- Refactored smoke and maintenance scripts around shared helpers, clearer
  runtime modes, explicit model-download behavior, and stronger exit/status
  reporting for the tiny all-model matrix and evidence script flows.
- Refactored source and test maintainability hotspots, including core source
  helper extraction, run-command test helper consolidation, core test topology
  cleanup, and validation-suite orchestration splits.
- Standardized assurance document openings, glossary examples, math rendering,
  and README/doc references so public docs match the current implementation and
  render consistently on GitHub.
- Reframed assurance-boundary prose around scoped evidence and configured
  weight-edit regression reviews.
- Updated repository surface metadata, security response wording, npm package
  identity metadata, and third-party notices to match the current packaged and
  optional dependency surfaces.
- Updated dependency floors and tool pins, including Torch, `matplotlib`,
  setuptools, `shellingham`, Ruff, markdownlint, and KaTeX.
- Updated `CODEOWNERS` to use the organization `core-maintainers` team for
  protected ownership rules.
- Updated the pre-commit workflow check context to report as `pre-commit`
  instead of the generic `run` job name.
- Updated contributor guidance with PR-ready local gate expectations, including
  docs, coverage, typed-surface, supply-chain, packaging, and public-evidence
  checks before protected-branch PRs are pushed for review.

### Removed

- Removed unverified TorchAO deployable evidence plumbing and kept deployable
  edit generation absent until a backend can provide complete sidecars and
  target-stack evidence.
- Removed public ClusterFuzzLite/fuzzer surfaces from the OSS repo layout and
  ignore surface.
- Removed transient release-hardening and release-checklist pages from the
  published docs tree so durable docs stay focused on current repository
  behavior and stable user-facing contracts.
- Removed stale docs workflow targeting for the retired `develop` branch.

### Fixed

- Fixed evidence-pack release-review edge cases, including report-assurance
  forwarding, dev-profile rejection, strict PASS requirements, runtime sidecar
  requirements, signed-pack requirements, and deployable sidecar semantic
  validation failures.
- Fixed evidence-pack verification and host evidence semantics so
  expected-failure reports and host model evidence are ineligible for strict
  assurance.
- Fixed invariant-vocabulary guard compatibility for quantized wrapper models.
- Fixed pseudo-accuracy handling so non-dev report generation fails unless
  pseudo metrics are explicitly allowed, and report output marks pseudo or
  non-assurance results visibly.
- Ratcheted critical coverage thresholds and added edge-path coverage for
  registry metadata and metrics runtime behavior.
- Fixed typed-surface mypy coverage after orchestrator consolidation by removing
  stale file paths from the maintained check list.
- Fixed stale workflow/check metadata after GitHub ruleset hardening so
  protected branches require current CI contexts only.
- Fixed smoke configuration presets for seq2seq model paths and the tiny matrix
  checklist network metadata.
- Fixed public documentation to refer to the packaged runtime tier policy as
  logical `runtime/tiers.yaml` while retaining the documented override path.
- Fixed secret-scanning false positives on model architecture names without
  changing adapter behavior.
- Fixed reporting test import ordering to satisfy the active pre-commit gate.
- Fixed additional guard and reporting compatibility edge cases, including
  variance fault-injection preservation, telemetry monkeypatch stability,
  canonical reporting imports, and shared check-script IO helpers.

## [0.9.0] - 2026-05-25

### Added

- Added strict assurance mode for `evaluate` and `verify`, including the
  `invarlock-weight-edit-regression-v1` claim set, central report verdicts,
  strict paired-length checking, and structured report-build evidence for
  synthesized, repaired, and fallback fields.
- Added adversarial verifier coverage for strict guard-chain enforcement,
  runtime provenance failures, mutated report fields, missing strict assurance
  claims, unsupported guard-status shapes, and installed-wheel strict
  verification/report rendering outside the repository tree.
- Added trust-model, strict assurance checklist, failure examples, alternatives
  comparison, runtime provenance guide, one-run lifecycle, guard-validation
  smoke, and empirical guard-evidence documentation.
- Added maintainer release and evidence gates: CVE audit reporting,
  `make dist-check`, content-validating `make release-evidence-check`,
  `make guard-validation-smoke`, release-evidence checklist coverage,
  wheel/sdist hash checks, SBOM checks, runtime image digest checks, strict
  example report bundle checks, and offline bundle validation.

### Changed

- Default `evaluate` assurance posture is now fail-closed strict mode for
  assurance evidence generation, and strict generated reports now use a
  pending-verifier top-level verdict until runtime provenance is checked by
  `verify`.
- Generated reports now distinguish declared runtime provenance from verifier
  confirmation, preserve a separate report-local verdict, and record the actual
  runtime-provenance verification result in `verify` output.
- Updated dependency and security tooling with a CodeQL action SHA refresh,
  Ruff 0.15.14, `idna>=3.15`, and
  `pymdown-extensions>=10.21.3`.
- Durable assurance and reference docs now describe the current strict contract
  without patch-release dating, and assurance documentation filenames now use
  numbered prefixes consistently except for the glossary.
- Config-driven run execution now uses `ConfigExecutionRequest` as the
  canonical request object across public command plumbing, internal delegated
  execution, delegated argparse, and container-launch argv serialization.
- GPT-2 smoke coverage now uses a user-journey runner with local, container,
  strict report-bundle, configurable no-op, quantized-subject, custom-edit,
  evidence-pack, and expected verifier-failure journeys, plus a final results
  table and `INVARLOCK_SMOKE_DEVICE` control for CUDA/CPU hosts.
- Release, empirical guard-evidence, verifier, runtime-provenance, guard
  evidence, and report-finalization paths now use typed request/result or
  manifest objects at their main trust boundaries, reducing duplicated
  ad hoc validation and serialization logic; strict guard blocking checks now
  reuse the canonical guard-evidence normalizer.
- `quant_rtn` is now explicitly an RTN quantize/dequantize simulation edit:
  reports distinguish theoretical packed-memory estimates from actual
  floating-point dequantized storage, canonical plan digests include meaningful
  edit parameters and selected targets, runtime-local parameter object IDs are
  kept under `runtime_debug` instead of normal report metadata, tied weights
  distinguish selected modules from physically quantized modules, and the edit
  emits per-module and aggregate quantization-error metrics.

### Removed

- Removed transient release-hardening and release-checklist pages from the
  published docs tree so durable docs stay focused on current repository
  behavior and stable user-facing contracts.

### Fixed

- Removed ambiguous `group_size`/4-bit paths from the built-in `quant_rtn`
  edit contract and sample overlays; real packed quantized artifacts should use
  adapter-backed or external subject workflows instead of this simulation edit.
- Fixed `quant_rtn` preview and digest metadata for tied weights so previews
  deduplicate the same physical parameters as apply, theoretical packed-memory
  estimates use unique parameters, and plan digests distinguish stable tied
  module groups without using runtime-local object IDs.
- Fixed `quant_rtn` report-plan naming so selected module names and physically
  quantized module names are no longer duplicated under ambiguous aliases, and
  runtime-local debug IDs are omitted from CI/release edit results unless
  verbose/debug output is explicitly requested.
- Fixed the strict assurance trust boundary so host/unverified provenance,
  custom guard order, dev/aggressive profiles, unsupported blocking statuses,
  fallback fields, and missing guard evidence cannot pass as strict assurance.
- Fixed the curated assurance test lane so it runs the strict assurance
  contract, verifier guard-chain, and strict paired-metric regression tests.
- Fixed empirical guard-evidence manifest validation so non-object diagnostics
  are reported once.
- Remediated `pip` and `urllib3` CVEs across the uv and workflow lock
  surfaces, cleared the stale `pip-audit` allowlist, and aligned the
  supply-chain workflow contract tests with the current disk-cleanup steps.

## [0.8.0] - 2026-04-23

### Added

- Added shipped public evidence under
  `invarlock/_data/public_evidence/published_basis/...` together with matching
  repo-visible `public_evidence/published_basis/...` source copies.
- Added maintainer smoke lanes for runnable docs, installed-wheel front-door
  flows, and default container journeys, including `make docs-live-fast`,
  `make packaging-smoke-front-door`, `make container-default-smoke`, and
  `make container-front-door-smoke` plus Podman siblings where applicable.
- Added `make workflow-lint` as a compatibility alias for the GitHub Actions
  workflow lint gate.
- Added `make security` for local supply-chain SBOM and `pip-audit` checks
  through an isolated `uv` security toolchain.
- Added versioned documentation publishing to GitHub Pages so release docs can
  live under stable paths such as `/0.8.0/` instead of sending installed users
  to moving `main` blob URLs.
- Added the `Qwen/Qwen2.5-7B` lane to declared `supported_experimental`
  coverage and expanded the maintained model inventory and evidence-sweep
  surfaces for the promoted set.
- Added repo-ready deferred candidate surfaces for `open_llama_7b`,
  `opt-1.3b`, `falcon-7b`, `glm-4-9b-chat`, and `distilbert-base-uncased`,
  including shipped presets/calibration configs, tuned reduced-pack
  parameters, and targeted sweep/test coverage.
- Added a bounded `scripts/evidence_packs/run_mini_pack_gate.sh` maintainer
  lane plus remote setup/smoke coverage for narrower evidence-pack recovery
  and promotion checks.
- Added explicit first-touch CLI inventory coverage for `invarlock --version`,
  `invarlock report --help`, and the package-native `invarlock advanced
  runtime-verify --help` surface across docs, tests, and smoke lanes.

### Changed

- Replaced the old assurance toggle with explicit
  `evaluate --execution-mode container|host` and
  `verify --runtime-provenance container|host`, and aligned the
  maintained docs/live-example/workflow surfaces to the same terminology.
- Renamed the public and maintainer bundle surface from proof packs to
  evidence packs across the CLI, contracts, docs, notebooks, scripts, and
  packaged public-evidence recipes.
- Versioned runtime-manifest verifier JSON as `runtime-verify-v1`, moved shipped
  evidence paths to logical `public_evidence/published_basis/...` locations, and
  made packaged runtime-profile provenance portable through `runtime/tiers.yaml`.
- Tightened the installed-wheel, docs-lint, and container maintainer gates
  around the supported public CLI and report paths.
- Refreshed pinned GitHub Actions for Node and uv setup in the CI, docs, and
  repo-hygiene workflows.
- Aligned Ruff pins across `pyproject.toml`, workflow lockfiles, and the
  pre-commit hook so local and CI lint formatting use the same Ruff release.
- Reworked the public onboarding docs around explicit wheel-user, evaluator,
  and repo-maintainer entry points, and replaced repeated report filename
  caveats with a shared artifact model centered on `evaluation.report.json`.
- Moved the runtime-manifest verifier onto the main CLI under
  `invarlock advanced runtime-verify` with the same Typer/Rich-style help and
  output conventions as the rest of the command surface.
- Made `invarlock report explain` accept `--evaluation-report` and resolve the
  linked subject/baseline run reports from bundle provenance when available.
- Promoted the HTML report from a minimal markdown wrapper to a structured
  browser surface with summary chips and quick-link navigation.
- Expanded the machine-readable model inventory to distinguish declared
  support, implemented coverage, usage-only checkpoints, and
  promotion-candidate inventories, while keeping tracked `public_evidence`
  limited to shipped published-basis fixtures.
- Standardized the shared CLI text output layer across `verify`,
  `report html`, `advanced policy`, `advanced evidence-pack`,
  `advanced runtime-verify`, and the top-level `doctor` findings and health
  summaries so status lines, warnings, and detail rows render consistently.
- Refreshed the `evaluate` first-screen banner and the exported HTML report
  shell with clearer visual hierarchy, stronger context framing, and
  dark-mode-aware styling without changing the underlying report content.

### Removed

- Removed the standalone `invarlock-runtime-verify` console script before it
  became a supported public entry point; use `invarlock advanced
  runtime-verify` instead.

### Fixed

- Fixed the evidence-pack clean-prune contract so the clean pruning lane is now
  model-tuned under the generic `prune_clean` scenario name, and retuned the
  Mistral 7B clean prune from 12% to 10% after a real H200 rerun showed that
  the old setting tripped the RMT clean-pass gate.
- Fixed live-example and installed-wheel smoke reliability by reusing writable
  Hugging Face caches, normalizing host-mode docs replay onto smoke-sized
  assets, tightening Python selection, aligning docs-only CI dependencies, and
  stabilizing rerun cleanup/output handling.
- Fixed minimal wheel and advanced evidence-pack verification coverage so
  installed distributions keep covering `doctor`, `verify`, `report html`,
  `advanced runtime-verify`, packaged contract loading, and strict
  evidence-pack verification outside the repo tree.
- Fixed evidence-pack correctness and recovery across MoE edit targeting,
  strict checksum path normalization, large-model baseline-report reuse,
  atomic artifact creation/reuse, and shared causal-model loading for
  non-standard causal checkpoints.
- Fixed evidence-pack remote recovery and mini-pack execution on recheck hosts
  by honoring model-specific queue overrides, normalizing remote repo aliases,
  tightening scenario-manifest drift checks, and hardening resume/setup smoke
  coverage.
- Fixed the `evidence_pack` / `evidence_pack_support` module boundary so the
  helper surface no longer relies on a cyclic runtime import that CodeQL flags
  as an unsafe import-order dependency.
- Fixed shell-harness and maintainer-surface drift by tightening the `python3`
  stub contract, pruning stale ignore/lint/deep-clean paths, and cleaning up
  remaining public runtime-provenance wording and standalone-product phrasing.
- Fixed release-hygiene drift by marking user-visible Makefile helper targets
  phony, documenting every active `pip-audit` allowlist entry, and aligning the
  workflow docs with the Node.js 22.18+ toolchain contract.
- Fixed release-branch workflow coverage so `release/v*` pushes run the normal
  CI, CodeQL, docs-validation, and tiny container smoke gates before tagging,
  while preserving PR docs artifacts before cleanup.
- Fixed report and observability export hardening by escaping report-derived
  HTML before browser rendering, normalizing Prometheus exposition output and
  Pushgateway path segments, and computing exporter success rates from total
  attempts.
- Fixed local release-gate ergonomics by documenting the CI-pinned `actionlint`
  install command used by `make workflow-lint`.
- Fixed typed-surface drift across pairing, dataset-plan, guard-policy,
  runtime-verifier, report-generation, and observability helper surfaces so
  the full `make lint` gate passes cleanly on the release branch.

## [0.7.2] - 2026-04-15

### Changed

- Refactored the test tree around owner-aligned surfaces, including runtime,
  reporting, guards, CLI, integration, lint, and CI buckets, and aligned the
  Makefile and path-contract checks to the normalized layout.
- Switched release publishing to a tag-plus-PyPI flow, removed public
  release-page asset uploads from the release workflow, and aligned release
  verification docs, workflow assertions, and citation metadata to the new
  release surface.
- Tightened scheduled verification and CI smoke coverage for the GPT-2 lane,
  gitleaks workflow assertions, and the maintained dependency pins used by the
  release and verification paths.

### Fixed

- Refreshed the security-sensitive dependency set used by the validated
  workflow surfaces, including `pytest 9.0.3`, `pillow 12.2.0`, and
  `cryptography 46.0.7`.
- Resolved code-scanning findings in the evidence-sweep and proof-pack helper
  scripts, removed unreachable CLI example logic, and completed the remaining
  ruff cleanup needed for the repository verification gate.

## [0.7.1] - 2026-04-12

### Added

- Clarified the minimal-install onboarding path and the exact
  `verify`/`report`/proof-pack command inputs so wheel-only users can validate
  artifacts without cloning the repository.
- Added the released
  `invarlock-<version>-public-contract-bundle.tar.gz` asset, including the
  manifest/schema inventory users can verify without cloning the
  repository.
- Added PR-time supply-chain enforcement with shipped-surface SBOM generation,
  `pip-audit` coverage for the base/`hf`/`advanced` install surfaces,
  repo-history `gitleaks` artifacts, tighter security-sensitive `CODEOWNERS`
  rules, and release-time supply-chain gates before publish.
- Added a canonical coverage-policy source plus PR-time `coverage-enforce` and
  typed-surface `mypy` gates, along with the new split owner modules they
  validate across config loading, reporting, runtime security, CLI execution,
  and orchestration.
- Added explicit `actionlint` and minimal wheel-install packaging smoke gates
  to the local make surface and CI workflow.
- Added an explicit workspace-Python selector for live smoke and telemetry
  scripts so local end-to-end wrappers prefer the repo `.venv` before generic
  interpreter fallback.

### Changed

- Tightened public docs, config comments, and CLI guardrails so the published
  OSS surface stays standalone, repo-agnostic, and aligned with the canonical
  `evaluate` / `verify` / `report` / `doctor` / `advanced` command set.
- Refactored config loading, runtime-security, evaluate execution, registry,
  and report assembly into smaller owner modules with stricter core/shell
  boundaries and no compatibility shims.
- Expanded the public contract catalog and JSON surfaces to publish
  `validation_keys`, `console_labels`, and canonical `metric_kinds`, and kept
  CLI/docs handling fail-closed when directories contain both `report.json`
  and `evaluation.report.json`.
- Simplified import surfaces so reporting and probe namespaces stay
  light-import-safe while concrete heavy implementations live behind their
  owning modules.

- Removed test/scientific-only packages from the base runtime where they were
  not required, moved MI-probe dependencies behind narrower extras, and
  refreshed workflow lockfiles to match the tightened CI and release surfaces,
  including `aiohttp==3.13.5` and `linkchecker==10.6.0` on the shipped docs
  and security paths.
- Pinned typed and packaging workflow lockfiles to include `mypy==1.20.0` and
  `wheel==0.46.3` so the new typed-surface and minimal wheel-install gates run
  under the shipped CI surface instead of relying on implicit tool installs.
- Bumped docs spell-check tooling from `cspell` `9.7.0` to `10.0.0`.
- Added pinned CI/release workflow tooling for `actionlint` `v1.7.7` and
  `gitleaks` `v8.30.0` as part of the new fail-closed workflow and
  supply-chain gates.
- Bumped the release publish action to `pypa/gh-action-pypi-publish`
  `1.14.0`.
- Raised the docs CI Node runtime from `18` to `22` so the refreshed
  spell-check toolchain remains on a supported engine.

- Refreshed workflow, security, CLI, config, and contract docs to match the
  new assurance model, supply-chain gates, fail-closed report validation, and
  light-import-safe module boundaries.
- Documented the standalone public contract bundle and the minimal-install
  verify/report/proof-pack onboarding path.
- Clarified secure-default runtime docs and user-facing guidance to describe an
  OCI container engine requirement first, keep Podman/Docker examples explicit,
  and scope Docker-only language to the local `act` workflow.

### Fixed

- Fixed accuracy-confidence labeling so accuracy metrics evaluate confidence
  width in true percentage points, while non-accuracy ratio metrics keep their
  ratio-width behavior.
- Fixed docs consistency CI by making the assurance cross-reference linter use
  self-contained sample reports instead of importing runtime report-building
  modules that require `numpy` under the docs-only workflow dependency set.
- Fixed the repo-owned Python selector so local `make`, smoke, and packaging
  paths all resolve through the workspace-aware selector, with the workspace
  `.venv` preferred before generic system Python fallback.
- Fixed metric-kind handling to fail closed across config resolution,
  multimodal metric propagation, report validation, and verification; unknown
  or stale aliases no longer bypass accuracy-specific checks.
- Fixed report validation and verification to fail closed when
  `validation_keys.json` is missing or malformed, reject ambiguous directories
  that contain both `report.json` and `evaluation.report.json`, and keep
  optional dependency failures precise at the command boundary.
- Fixed report validation to return invalid when `jsonschema` is unavailable or
  broken, instead of accepting partially validated payloads.
- Fixed MI probe subsampling so activations and targets stay paired, and
  normalized tensor handling for GPU and grad-tracking tensors before NumPy /
  scikit-learn processing.
- Fixed release, security, and live-smoke workflow behavior around immutable
  tag resolution, fail-closed CodeQL execution, shipped-surface dependency
  auditing, and repo-managed interpreter selection for end-to-end scripts.
- Fixed the Python 3.13 advanced install surface so shipped `gptq`/`advanced`
  extras no longer pull unsupported upstream `auto-gptq` builds on the PR
  supply-chain path; GPTQ remains available on the narrower Linux stacks that
  upstream packaging currently supports.

## [0.7.0] - 2026-04-09

### Added

- Added first-class GPT-OSS causal support and pilot Ministral 3 8B/14B
  presets, calibration configs, and support-matrix/catalog coverage.
- Added a CUDA-capable container runtime image path for GPU hosts, smoke-sized
  calibration configs, and a split CLI smoke matrix with fast, negative-path,
  and GPT-2 realistic lanes.
- Added broader explicit per-file coverage thresholds, repo-wide debt
  checklists, and tighter architecture guardrails for the newly split core,
  reporting, and test owners.

### Changed

- Refactored large runtime, reporting, proof-pack, and test owners into
  smaller modules with tighter shell/core boundaries and clearer ownership.
- Reorganized the test suite around behavior-based file placement, `_support_*`
  helper modules, and split previously monolithic core/CLI/reporting tests into
  focused suites.
- Updated smoke and calibration maintainer flows to use the repo-selected
  Python, dedicated smoke configs, and lane-oriented scripts instead of the
  earlier monolithic CLI smoke harness.

- Bumped workflow and dev-security dependencies including `cryptography` to
  `46.0.7`, `ruff` to `0.15.9`, `katex` to `0.16.45`, and refreshed the pinned
  CodeQL action state and Dependabot handling.
- Added a `cu128` runtime-image lockfile for the CUDA container runtime path.

- Refreshed maintainer and user docs around profile-driven token floors, smoke
  strategy, calibration surfaces, and the current host / container
  operating model.

### Fixed

- Fixed `quant_rtn` and report-generation fail-closed behavior so noop edits,
  failed subject runs, malformed primary-metric outputs, and invalid baseline
  pairing states no longer emit misleading downstream artifacts.
- Fixed delegated config execution by routing runtime delegation and
  calibration through a package-internal config-runner module instead of a
  hidden public CLI command, and aligned container vs host tiny-smoke
  semantics by forwarding and resolving `tiny_relax` provenance consistently.
- Fixed host and container live-demo paths across GPT-2 and 14B model
  flows, including CUDA runtime selection, HF cold-cache fallback handling,
  non-GPT-2 layer-count reporting, regenerated report runtime manifests, and
  primary-metric acceptance handling.
- Fixed developer-path regressions around Python interpreter selection, the
  mypy gate, Dependabot/CodeQL updater stability, ClusterFuzzLite Docker
  inputs, and repo gate coverage expectations.
- Reduced repo-wide static debt by removing remaining source `type: ignore`
  suppressions, narrowing broad exception fallbacks, and hardening
  observability, eval, calibration, and adapter boundary paths.

## [0.6.0] - 2026-04-04

### Added

- Added `google/gemma-4-E2B-it` as the shipped `supported_experimental`
  Gemma 4 text lane with a causal preset, calibration config, and support-
  matrix/catalog updates.
- Added phase-1 multimodal evaluation support with the built-in
  `hf_multimodal` adapter, the `vision_text` dataset provider, multimodal
  pairing/provenance wiring, and a Gemma 4 image-text preset plus local demo
  fixtures.
- Added proof-pack evidence levels and reviewer summaries to generated
  manifests and report outputs so artifact bundles surface review context more
  directly.
- Added targeted regression coverage for Gemma 4 loading/profile resolution,
  multimodal batching, baseline pairing, measured classification reporting, and
  the new public CLI assurance surface.

### Changed

- Unified the old assurance UX under explicit host/container runtime modes
  across `evaluate`, `verify`, and `report verify`, replacing the earlier
  split between `--mode local` and the explicit unverified-provenance verify
  bypass.
- Refined `report` and `verify` CLI input handling, help text, and artifact
  loading so local verification and report review flows behave more
  consistently.
- Hardened shipped smoke and evidence-sweep helpers around tiny/GPT-2 bootstrap,
  tokenizer loading, smoke follow-ups, markdown example rewriting, and trusted-
  local verification so local and CI command surfaces stay aligned.
- Tightened proof-pack remote-setup and shell-harness checks and kept the
  support/evidence docs in sync with the post-`v0.5.1` assurance model.
- Hardened reporting, evaluation, orchestration, and guard helper contracts
  around numeric coercion, fallback validation, retry signaling, iterator
  handling, and config isolation, with expanded targeted regression coverage.

- Bumped workflow `aiohttp` from `3.13.3` to `3.13.4` and pinned runtime/fuzz
  builder inputs more strictly for deterministic post-release smoke and
  packaging behavior.
- Updated Hugging Face runtime requirements and locks to `transformers==5.5.0`
  for Gemma 4 support.

- Refreshed CLI/reference/user-guide pages, shipped preset comments, and
  notebooks to teach the new assurance UX and the current host verify
  pattern consistently.
- Documented the proof-pack reviewer-summary surface and the writable dataset
  cache fallback path in the relevant reference and user-guide pages.
- Updated support and dataset docs to document the Gemma 4 E2B pilot lane and
  the new `vision_text` image-text evaluation flow.

### Fixed

- Fixed Gemma 4 causal and multimodal loading paths so text and image-text
  runs resolve through the intended adapters, stay on the supported
  Transformers surface, and no longer fail on the Gemma 4 image-token
  truncation mismatch path.
- Fixed dataset loading on read-only or unwritable cache paths by retrying with
  a writable fallback cache.
- Fixed multimodal reused-baseline reporting so raw run artifacts now preserve
  measured `metrics.classification` counts instead of falling back to
  `pseudo_config` on successful image-text runs.
- Fixed report schema fallback validation so allowlist state stays isolated
  across runs and blank identifiers are rejected consistently when
  `jsonschema` is unavailable.
- Fixed snapshot-restore retry/fallback signaling, multimodal metric scalar
  handling, boolean-as-number validation gaps, and invariant iteration failure
  handling in core evaluation and reporting paths.
- Fixed host evaluation and verification ergonomics so local host runs,
  report verification, and docs/notebook examples all use the same explicit
  assurance vocabulary.

## [0.5.1] - 2026-04-02

### Added

- Added a lightweight container push smoke lane built around
  `sshleifer/tiny-gpt2`, a local JSONL fixture, and the new `Tiny Container
  Smoke` workflow.
- Added a heavier GPT-2 canary preset and workflow for scheduled and manually
  dispatched end-to-end provenance checks.
- Added a tracked broad-exception review-bucket contract so remaining blanket
  catches are explicitly classified and linted instead of drifting silently.
- Expanded the coverage-enforcement inventory to include newly split
  implementation owners and helper surfaces as first-class critical files.
- Added package-native Ed25519 proof-pack manifest signing, verification, and
  key-generation flows so signed proof-pack verification no longer depends on
  host `gpg` tooling.
- Added stricter proof-pack remote-setup smoke coverage and higher-level
  harness checks around package installation, source provenance, and remote
  validation preflights.

### Changed

- Drove a repo-wide hardening and architecture cleanup pass across trust-
  critical evaluation, runtime provenance, proof-pack verification,
  determinism, registry, invariants, run orchestration, and reporting flows.
- Continued the shell/core split so CLI shells hand policy and owner logic to
  typed core and reporting helpers instead of owning fallback decisions.
- Decomposed the largest owner modules across runtime security, run
  orchestration, run execution, report building, verification checks, and
  proof-pack handling into smaller implementation files with stronger guardrail
  coverage.
- Converged runtime-manifest verification onto a single package-native Python
  path so product provenance, `advanced runtime-verify`, and
  `make runtime-verify` all exercise the same verifier implementation.
- Reworked proof-pack signing and verification around the same package-native
  Ed25519 manifest-signature contract used by the installed CLI and shell
  harnesses.
- Hardened container smoke and tiny-matrix flows so they rebuild the local
  runtime image when needed, prefer the repo-selected interpreter, bootstrap
  the CPU-only Hugging Face stack deterministically, and keep local and CI
  runtime behavior aligned.
- Ratcheted refactored split owners to stricter 95% and 100% per-file coverage
  thresholds where the current suite supports it.

- Patched vulnerable workflow locks and tightened smoke-workflow dependency and
  asset caching behavior for more deterministic CI execution.
- Updated verification and coverage gates so the packaged verifier and the
  newly split owner modules are exercised directly in local and CI runs.
- Bumped workflow and release security pins including `cryptography` to
  `46.0.6`, `pygments` to `2.20.0`, and the Sigstore GitHub Action used by the
  release workflow.
- Bumped `aiohttp` from `3.13.3` to `3.13.4` across maintained workflow
  requirement locks.

- Refreshed docs to match the post-`v0.5.0` architecture and operations model,
  including the shell/core redesign, current evaluate contract, and updated
  report-artifact guidance.
- Updated maintainer smoke notes to distinguish the push-gated tiny container
  smoke from the heavier GPT-2 canary workflow.
- Documented the Python-only runtime-verifier contract and removed the obsolete
  external-verifier environment-variable guidance.
- Updated the architecture/security references so runtime provenance
  ownership now explicitly points at the package-native verifier instead of an
  external-binary model.

### Removed

- Removed remaining compatibility surfaces that no longer fit the stabilized
  architecture, including legacy command shims, reporting facades, owner-layer
  patch-sync wrappers, the retired legacy RMT module, stale lazy export
  placeholders, and other shell-leaking or test-only indirections that had
  survived earlier migrations.
- Removed the repo-local Rust runtime verifier crate and the
  `INVARLOCK_RUNTIME_VERIFIER` product override so runtime provenance now has
  a single package-native verifier path.
- Removed the proof-pack `gpg` signing and verification path in favor of the
  package-native Ed25519 manifest-signature flow.

### Fixed

- Delegated and containerized evaluation reports now emit container execution
  provenance into their runtime manifests.
- Runtime provenance and proof-pack verification now fail closed by default on
  artifacts without verified provenance, mutable runtime-image refs without digests, and
  unsigned or unverifiable proof-pack manifests unless the explicit unverified-provenance
  override is set.
- Runtime provenance now uses the packaged Python runtime-manifest verifier
  directly, removing path-dependent behavior from product verification.
- Tiny container smoke exports now write to host-writable paths, and unsigned
  proof-pack smoke runs use an explicit unverified-provenance override instead of
  implicitly depending on legacy behavior.
- Narrowed active-path broad exception fallbacks across core, guards, and CLI
  flows, and removed the remaining trust-critical broad catches.
- Restored calibration and evaluate/report edge behavior after the refactors,
  and resolved the post-split typing and coverage regressions surfaced by the
  tighter repo gates.
- Fixed release publishing and recovery paths around existing tags and
  dist-only uploads.
- Proof-pack maintainer packaging now fails closed when Git-backed source
  provenance cannot be collected, and explicit `--device cuda` delegation now
  rejects hosts without visible NVIDIA runtime support instead of silently
  dropping GPU passthrough.
- Fixed the runtime image and smoke bootstrap paths so container-backed Linux smoke
  runs install the CPU-only torch stack deterministically, reuse writable HF
  caches, and no longer depend on stale local runtime images or host `PATH`
  quirks.
- Restored 100% proof-pack shell-harness coverage and fixed warning-path shell
  helpers that had been swallowing finalize, evaluate, or verify failures.

## [0.5.0] - 2026-03-25

### Added

- Added an offline release-verification bundle generator and reference docs for
  auditing release artifacts without network access.
- Added public model-family and runtime-manifest contracts, packaged contract
  artifacts in wheels, and contract-sync automation for shipped distributions.
- Added stronger proof-pack manifest and provenance tooling, package-native
  proof-pack verification, and new proof-pack `inspect` / `build` command
  flows for packaged verification artifacts.
- Added replacement-model support lanes, pilot presets, and automated model
  evidence-sweep tooling/workflows for maintaining shipped support claims.

### Changed

- Simplified the public CLI contract around `evaluate`, `verify`, `report`,
  `doctor`, and `advanced`; proof-pack, policy, plugin, and calibration flows
  now live under the `advanced` namespace, and core trusted-host evaluation now
  uses `--mode local`.
- Replaced the hidden proof-pack `_run` shim with a repo-only Python config
  runner backed by a shared internal config-execution API, so proof-pack and
  calibration internals no longer depend on a shadow CLI command surface.
- Tightened evaluate/verify isolation so generated configs stay invocation
  local and policy/coverage recomputation remains aligned with current runs.
- Moved runtime and repo workflows to secure-by-default behavior, including
  safer runtime-image resolution/container defaults and tighter integration
  protections around Dependabot activity.
- Optimized evaluation data loading, Hugging Face adapter/model-loading paths,
  model-profile resolution, and CLI run/bootstrap startup flows to reduce local
  evaluation overhead.
- Refactored grouped `make test-*` targets to share a single recipe body, and
  `make verify` now includes `make runtime-verify` so the Rust runtime-manifest
  verifier is exercised as part of the main verification gate.
- Pinned workflow and proof-pack helper dependencies into checked-in
  requirements files, and updated CI/release automation to run against the
  configured `setup-python` interpreter with tighter permission scopes.
- Hardened the exhaustive CLI smoke runner and expanded active evaluation
  coverage thresholds.
- Refreshed shipped model lanes and presets around evidence-backed support,
  including `hf_text` causal-eval defaults, updated supported-model coverage,
  and removal of the legacy ONNX adapter surface.
- Simplified the Markdown evaluation report by folding the
  dashboard into a single Executive Summary section and removing the
  hand-maintained contents block.

- Bumped `ruff` from `0.15.6` to `0.15.7`.
- Bumped `actions/cache` from `5.0.3` to `5.0.4`.
- Bumped `actions/download-artifact` from `7` to `8`.
- Bumped `actions/upload-artifact` from `5` to `7`.
- Bumped `katex` from `0.16.28` to `0.16.38`.
- Bumped `flatted` from `3.4.1` to `3.4.2`.

- Rewrote the public onboarding flow around `evaluate` → `verify` →
  `report html`, moved advanced command guidance behind the `advanced`
  namespace, and added migration notes for the simplified CLI surface.
- Added a release-verification guide covering the new offline bundle flow and
  refreshed related security best-practice references.
- Clarified proof-pack wheel-boundary, scenario, and verification guidance, and
  refreshed related CLI, contracts, and adapter reference material.
- Documented the maintained Qwen2.5-14B proof-pack sentinels, reproducible setup
  guidance, and the new secure-default proof-pack bulk-run defaults.
- Updated report-reading/reference docs to match the streamlined Executive
  Summary-first Markdown report layout.
- Added live execution verification for runnable Markdown examples, documented
  the new `docs-live` path and runtime-image prerequisites, and kept hosted docs
  CI on the non-live validation path.
- Documented proof-pack wheel verification and the qualification criteria for
  replacement model candidates.

### Removed

- Removed the `QwQ-32B` model lane from the repo, including its maintained
  catalog/support references and its shipped preset and calibration configs.

### Fixed

- Hardened CLI backend, doctor, plugin, and verification checks, including
  safer remote-code defaults, plugin catalog/install surfaces, and
  release-profile overhead enforcement.
- Fixed the CLI runtime-verifier test shim to use the active test interpreter,
  which keeps nested verify/proof-pack provenance tests aligned with the
  installed Python environment.
- Tightened core profiling, security, typing, report-type validation, and local
  model-profile resolution behavior.
- Proof-pack scenario, staging, and shell execution flows now honor one-sided
  manifests, pin helper installs, normalize sparse YAML/JSON staged presets,
  use the active Python interpreter, keep no-`jq` paths deterministic, and
  remain portable across hosts.
- Proof-pack remote/bulk-run and replay flows now fail fast on missing
  `INVARLOCK_ALLOW_REMOTE_CODE`, default to eager attention plus copied
  baselines for secure-default remote runs, keep bounded queues authoritative,
  log the effective runtime mode, reuse generated checkpoints, and keep
  maintained sentinel lanes aligned with the actual evaluated window plan.
- Secure-default runtime delegation now mounts absolute preset, baseline,
  subject, model, and output paths, passes CUDA GPUs through, preserves
  delegated reports written outside the repo mount, and mounts external
  symlink targets needed by local-checkpoint flows.
- Fixed per-file coverage enforcement to include the full thresholded surface
  in generated coverage reports, and ratcheted additional CLI/core/reporting
  branch floors to 95% and 100% where the current suite now supports them.
- Fixed secure-default direct `invarlock evaluate` to mount absolute
  `--preset` and `--baseline-report` paths, and updated the maintained Qwen2.5
  14B sentinels to stage and normalize their evaluate inputs against the saved
  baseline schedule before replaying saved-model checks.
- Aligned the Scorecards workflow with upstream pinning, tightened
  Scorecards/CodeQL permissions, and fixed notebook ordering needed for release
  pre-commit validation.
- Repaired local runtime evaluation and security-default quickstart flows so
  repo checkouts prefer a locally built runtime image, respect the runtime
  container entrypoint, and document the current `plugins list` CLI form.
- Fixed remote-evidence launcher Python discovery and aligned proof-pack nested
  verification expectations with the packaged verifier behavior.
- Hardened ClusterFuzzLite/runtime security integration and policy-pack digest
  verification in fail-closed paths.
- Fixed container-backed model evidence sweeps and exported checkpoint flows to
  use container-safe preset/report paths, publish generated artifacts back to
  the requested host output root, and save tokenizer assets alongside edited
  model weights for local reruns.
- Fixed Markdown report rendering for schema-valid reports that omit
  `artifacts.generated_at`, and suppressed empty window-plan placeholders in
  first-screen summaries.

## [0.4.0] - 2026-03-14

### Added

- Published stable public contracts for support matrices, adapter capabilities,
  plugin compatibility, proof-pack manifests, and policy packs, along with new
  CLI policy tooling and shipped public evidence fixtures for published-basis
  lanes.
- Added dataset and RMT provenance to evaluation reports and expanded
  claim-surface consistency checks across docs and verification flows.

### Changed

- Refactored the trust-critical `verify`, runner, variance, and spectral paths
  into thinner orchestration shells with split helper modules and stronger
  per-file coverage thresholds.
- Raised the project-wide coverage floor to 90%, expanded the enforced critical
  surface, and reorganized CLI/core/eval/reporting tests around behavior-based
  layouts and names.
- Default local tooling now resolves to Python 3.12, docs linting includes
  spellcheck, and repo housekeeping/ignore rules were tightened around generated
  outputs and shipped fixtures.
- Docs-only CI now runs on `staging/next` and `main`, with markdown and
  spellcheck lint enforced as blocking checks instead of advisory-only steps.
- Removed legacy CLI/reporting/config surfaces and dropped legacy proof-pack
  layout compatibility.

- Added docs spellcheck tooling and pinned repo formatter/build tooling for
  reproducible local and CI verification.
- Bumped GitHub `actions/cache` to v5.

- Renamed and tightened assurance notes, narrowed the public claim surface, and
  expanded reference docs for contracts, calibration, proof packs, and policy
  provenance.
- Refreshed README and test/example wording to match the stabilized
  evaluate/report/verify contract and current repo structure.
- Updated public docs to describe the canonical five-stage guard chain,
  including the terminal invariants pass shown by current CLI output.

### Fixed

- Enforced verify-policy parity and preserved guard-contract parity when runs
  reuse or compare baseline evidence.
- Repaired quickstart evaluation flows, smoke helper runners, and plugin JSON
  listing so lightweight command paths no longer instantiate dataset providers.
- Repaired the trusted-publishing workflow pin, enabled idempotent reruns for
  existing version uploads, and updated GitHub Release bundling to accept the
  current Sigstore JSON signing artifacts used by the `v0.4.0` pipeline.
- Hardened proof-pack verification to reject stray JSON outputs, use portable
  UTC helpers, and keep pack verification behavior fail-closed.
- Preserved tiny-relax provenance, MLM telemetry, and verify drift parity
  across reporting and CLI flows, and skipped overhead gating during
  calibration sweep runs where appropriate.
- Suppressed known benign GPT-2-style Hugging Face load-report noise while
  preserving actionable missing, unexpected, and mismatched checkpoint warnings.
- Cleared the remaining CodeQL backlog and completed the current OpenSSF
  hardening pass.

## [0.3.12] - 2026-02-27

### Added

- Coverage thresholds now enforce split-module branch floors for critical CLI/reporting paths.

### Changed

- Refactored CLI run/report builder flows into smaller modules and injected explicit run-command dependencies.
- Tightened exception-hygiene handling across `run`, `report`, and `doctor` command paths.
- Repository housekeeping now excludes research pipeline artifacts from tracked source files.

- Bumped `katex` from `0.16.27` to `0.16.28`.
- Bumped `markdownlint-cli2` from `0.20.0` to `0.21.0`.

- Replaced remaining legacy assurance-label wording with evaluation terminology
  in docs.
- Clarified calibration policy/preset guidance and aligned ASCII diagram connector formatting.

### Fixed

- Hardened config include resolution and plugin subprocess path handling in CLI flows.
- Normalized doctor/plugin command exit semantics for stable profile-specific failure behavior.
- Strengthened reporting fail-closed schema behavior with network refcounting and schema patch hardening.
- Hardened overhead/tiny-relax guard handling and config/profile gate-control enforcement.
- Made observability alerting import-safe when `requests` is unavailable.
- Hardened docs command runner security checks and enforced pip-audit execution.

## [0.3.11] - 2026-02-12

### Added

- Added targeted regression coverage for quantization clipping, spectral guard branches, and report-schema edge cases.

### Changed

- Plugin detection flow updated to detect AWQ support through the lightweight `awq` module path.
- Spectral guard handling updated to treat `gate_proj` as an FFN projection in gating paths.

### Fixed

- CLI plugin listing avoids importing AWQ at discovery time.
- Reporting schema accepts nullable dataset window seeds and structured `system_overhead` payloads.
- Quantization RTN outlier clipping path is hardened for fp16-safe behavior.

## [0.3.10] - 2026-02-08

### Added

- Proof packs: new guard showcase suite and expanded scenario coverage (scenario filtering/errors-only mode, suite-scoped scenarios, and model override support).
- Proof packs: new demo/probing artifacts (verdict tables generator, VE `ve_probe` sidecar, and additional RMT/spectral/variance showcase injections).
- CI: add Python 3.12 smoke and scheduled weekly verification.

### Changed

- CI: make release/CI verification more reproducible (deterministic `verify-full`) and improve local `act` ergonomics.
- Docs CI: allow on-demand runs via `workflow_dispatch`.
- Proof packs: strengthen “evidence signal” outputs and tighten fail-closed behavior for verdict/task failures.

- Proof packs: harden dependency preflight and net-enabled install behavior (require `huggingface_hub` where needed; ensure `accelerate` is available).

- Docs: fix markdown link fragments.
- Proof packs: clarify evidence vs proof-grade posture and document new artifacts (intervention summary + VE probe sidecar).

### Fixed

- Guards/variance and VE: improve Mixture-of-Experts compatibility (fused expert weight layouts, broader VE layer discovery, and Mixtral `block_sparse_moe` support) and harden variance defaults/probes.
- Proof packs: improve reliability and determinism of demos (retuned injections/detectors, more robust packaging of probe sidecars, and safer behavior when reports exist but evaluation exits nonzero).
- Assurance: close verification/baseline evidence gaps and tighten audit coverage.
- CLI/eval/tests: stabilize CI help-smoke output, accept extra `load_dataset` kwargs, and allow warn-only determinism.

## [0.3.9] - 2026-02-03

### Changed

- README: refresh above-the-fold header layout, including a banner-sized logo lockup and centered badges.
- Branding: make the README logo lockup more logomark-dominant and add a dark-mode logo variant.
- Branding: logomark-only avatar asset (`docs/assets/invarlock-mark.svg`) for GitHub profile usage.
- Documentation CI can now be run on demand via `workflow_dispatch`.

### Fixed

- CI: update workflow test paths after the report artifact rename.
- Tests: apply ruff-format to warning suppression coverage test.
- CLI: `invarlock report explain` drift gate now prints the resolved drift band (no hard-coded threshold).
- CLI: align `invarlock report` “ARTIFACTS” block so artifact paths start in the same column.
- Observability: CPU health check no longer fails when platform CPU count is unavailable.
- Proof packs: config generator can emit configs to stdout without relying on `/dev/stdout`.
- Tests: stabilize the end-to-end pipeline memory management integration test with a PyTorch warm-up.
- Tests: build-wheel packaging test uses `build --no-isolation` to avoid network in offline environments.
- Tests: import-safety venv integration test skips cleanly when network is unavailable.

## [0.3.8] - 2026-02-02

### Added

- CLI: `--version` / `-V` flag (alias of `invarlock version`) to print the InvarLock version (plus report schema version when available).
- `invarlock evaluate` summary now includes total runtime and confidence interval.
- Proof packs: `verify_pack.sh --strict` (or `PACK_STRICT_MODE=1`) to fail closed on missing/invalid GPG signatures and unexpected pack contents.

### Changed

- **Breaking:** Rename legacy evaluation artifacts to “report” across artifacts,
  docs, scripts, notebooks, and Python API surfaces.
- **Breaking:** CLI terminology unified on `evaluate`.
- Config: reject legacy HF v4 load keys `model.torch_dtype`, `model.load_in_8bit`, and `model.load_in_4bit`; use `model.dtype` and/or `model.quantization_config`.
- Evaluation report bundle filenames updated (JSON: `evaluation.report.json`, Markdown: `evaluation_report.md`).
- Presets: bump default WikiText-2 dataset seed for the causal LM preset from `42` → `43`.
- Proof packs: `manifest.json` records `checksums_sha256_digest` (sha256 of `checksums.sha256`) and may record `signing_key_fingerprint` when signed.

- Require `transformers>=5.0.0` and `huggingface_hub>=1.0.0`.

- Update guides and notebooks for evaluation reports and renamed commands/pages.
- README: add logo, community links, citation snippet, limitations, and quickstart output excerpt.
- Drop legacy Transformers v4 config key documentation and fix minor formatting/typos.

### Fixed

- HuggingFace/Transformers v5 compatibility: migrate load contracts and use `dtype=` where required.
- Reduce noisy HuggingFace/Transformers warnings in `ci`/`release` CLI output.
- Adapters: snapshot config serialization no longer emits deprecated attributes.
- Scripts: CLI example validator ignores internal tool dirs and supports external paths.
- CLI: keep `invarlock calibrate` import-safe so docs/example validation can run without torch installed.
- Proof packs: fix `verify_pack.sh` legacy report discovery for nested
  `evaluation.report.json` files.
- Proof packs: close a tamper-evidence gap by binding `checksums.sha256` to the signed manifest (and enforcing “no extra files” in strict verification).

## [0.3.7] - 2026-01-22

### Added

- Role-based HuggingFace adapters with updated auto-routing (replaces model-name adapters).
- Proof packs: v2 pack layout, scenarios manifest, and assurance verdict generation.
- CLI flags: `invarlock run --edit-label` and baseline-report reuse on the
  retired evaluation command.
- CI notebook smoke runner (`scripts/docs/verify_notebooks_smoke.py`).
- Task-metric overrides, richer telemetry snapshots/reports, and CLI
  progress/NO_COLOR output refinements for longer-running evaluation flows.

### Changed

- Proof-pack workflows hardened: baseline-report reuse, calibrate-only behavior, tuned-params hygiene, and improved task sizing/memory planning.
- Legacy evaluation artifact rendering was refreshed with revamped Markdown
  output, richer HTML/glossary support, and updated report terminology.
- Presets/overlays updated for new adapter roles and additional model families.
- CI: bump `actions/download-artifact` to v7; remove the legacy B200 backend validation harness.

- Expanded and consolidated guides across CLI, configs, datasets, guards, proof packs, and notebooks.

### Fixed

- Adapters: Mixtral support, improved auto-detection, and hardened causal describe/weight tying.
- Proof packs: enforce CI floor constraints, mitigate OOM/missing-tensors cases, and make verification more resilient.
- Reporting/eval: avoid duplicate synthetic samples and preserve primary-metric drift band handling.

## [0.3.6] - 2026-01-13

### Added

- Measurement contracts for guard estimators (approximation-only, GPU/MPS-first) recorded in reports and enforced by `invarlock verify --profile ci|release`.
- Evidence pack suite workflow split: `scripts/evidence_packs/run_suite.sh --calibrate-only` (stop after preset generation) and `--run-only` (resume remaining tasks).
- Evidence pack suite knob for controlled experiments: `PACK_GUARDS_ORDER`.
- Added the primary-metric tail gate end to end, including runner evaluation,
  report rendering, and `explain-gates` visibility.

### Changed

- Runtime configuration was made canonical and expanded beyond `ci` / `release`
  presets so profile-driven runs, overlays, and preset paths stay aligned.
- B200 calibration configs now default to `guards.order: [invariants, variance, invariants]` (drops spectral/rmt) to avoid CPU-bound SVD (`torch.linalg.svdvals` / MKL `sgesdd`) dominating wall time and making GPUs appear idle during calibration.
- B200 calibrated presets now include `guards.order`, and only include `guards.spectral` / `guards.rmt` sections when those guards are enabled (run a smaller follow-up calibration pass if you need spectral caps or an RMT ε).
- B200 bootstrap defaults HuggingFace caches under `${OUTPUT_DIR}/.hf` (override with `HF_HOME` / `HF_HUB_CACHE` / `HF_DATASETS_CACHE`) to avoid small root-disk partitions on GPU nodes.
- `invarlock evaluate` now honors `guards.order` when provided by `--preset` (instead of always forcing `["invariants", "spectral", "rmt", "variance", "invariants"]`), so evaluate matches the calibration preset’s intended guard set.

- Bump katex from 0.16.25 to 0.16.27.
- Bump markdownlint-cli2 from 0.19.1 to 0.20.0.

### Fixed

- Fixed calibration and drift-stat edge cases so single-sample statistics and
  no-overlap calibration runs no longer crash under narrow data conditions.
- Fixed B200 scheduling and evaluation reliability on constrained GPU hosts,
  including single-GPU runs, restored edit evaluation flow, and corrected
  metric parsing for generated reports.
- Fixed degraded primary-metric and legacy report handling so pairing
  mismatches, non-finite metrics, and degraded verdicts surface correctly
  through the generated artifacts.

## [0.3.5] - 2026-01-02

### Added

- Evidence pack bash test suite (`scripts/evidence_packs/tests/*`, `scripts/evidence_packs/tests/run.sh`) with deterministic command mocks and optional branch/line coverage checks.
- Evidence pack runtime helpers (`scripts/evidence_packs/lib/core/runtime.sh`) plus pack build/verify helpers (`scripts/evidence_packs/run_pack.sh`, `scripts/evidence_packs/verify_pack.sh`) to capture artifacts during long runs.
- Perplexity token-id sanitization to mask out-of-range IDs (and ignore them in labels) instead of triggering device-side asserts.

### Changed

- WikiText-2 window stratification now uses a deterministic offline byte-level n-gram scorer (replaces the GPT‑2 scorer) to keep window selection stable across model families and avoid implicit model downloads.
- B200 validation suite is dynamic-scheduling only; dependency promotion is centralized to reduce queue lock contention and improve throughput.
- B200 generated configs default to `guards.order: [invariants, rmt, variance]` to avoid slow CPU SVD during calibration; spectral caps are not produced unless you re-enable spectral calibration separately.
- B200 bootstrap defaults HuggingFace caches under `${WORK_DIR}/hf_home` to avoid small root-disk partitions on GPU nodes.

- Updated CLI/dataset/env-var references for the new difficulty scorer and removal of `INVARLOCK_SCORES_BATCH_SIZE`.

### Removed

- `INVARLOCK_SCORES_BATCH_SIZE` (the WikiText‑2 difficulty scorer no longer batches on device).

### Fixed

- B200 harness: treat 30B+ models as “large” for overhead-skip heuristics to avoid double-loading stalls.

## [0.3.4] - 2025-12-28

### Added

- Chunked snapshot/restore support for HF adapters to reduce peak memory during retries.
- Evidence pack workflow helpers (run_suite + scheduler/queue utilities + model creation tooling).

### Changed

- CI/Release baseline pairing is fail-closed: `invarlock run --baseline ...` now requires valid `evaluation_windows` evidence and enforces dataset/tokenizer/masking parity.
- CI/Release report generation now requires `paired_windows` evidence and rejects non-perfect window pairing.

- Updated artifacts, CLI, and environment variable references for snapshot fallback and baseline pairing requirements.

## [0.3.3] - 2025-12-21

### Added

- Token-weighted paired Δlog-loss bootstrap support (core bootstrap + primary metric + variance guard).
- New strictness/override toggles: `INVARLOCK_EVAL_STRICT`, `INVARLOCK_GUARD_PREPARE_STRICT`,
  `INVARLOCK_ALLOW_CALIBRATION_MATERIALIZE`, `INVARLOCK_ALLOW_CONFIG_INCLUDE_OUTSIDE`.
- RMT activation helper paths for outlier collection and activation-required guard flows.
- Report metadata for guard prepare failures and evaluation soft-fail context (`metrics.eval_error`).

### Changed

- Window pairing enforcement now tracks overlap vs duplicate fractions and detects count mismatches;
  CI/Release reports require perfect pairing, non-overlapping windows, and coverage floors.
- Determinism preset chooses `CUBLAS_WORKSPACE_CONFIG` based on GPU memory and disables
  `TOKENIZERS_PARALLELISM` under strict settings.
- Guard metric impact reporting introduced paired bare/guarded primary-metric
  measurements; primary metric `display_ci` is aligned with log-space CI for
  perplexity metrics.
- B200 validation workflow upgraded to v2.1.0 with dynamic scheduling, GPU lock management,
  and expanded task orchestration scripts.

- Expanded B200 validation guide with v2.1.0 workflow details and scheduler/queue notes.
- Assurance docs, CLI guidance, and environment variable references refreshed for new behavior.

### Fixed

- Calibration data slicing now supports iterables with optional materialization and clearer errors.
- Sequence hashing now includes per-sequence lengths to avoid ambiguous digests.
- Variance guard predictive gating improves min-effect and regression reasoning.

## [0.3.2] - 2025-12-14

### Added

- Calibration CLI (`invarlock calibrate`) and runtime modules for policy and guard tuning.
- Determinism utilities and CLI flows to exercise repeatable runs and presets.
- Bench policy regression harness and additional regression tests for guards and reports.
- Benchmark policy regression golden `bench-golden-2025-12-13` (`ae8094204c998fc51bf51052d7d1457d3cdc17bab9bc4785e88c4f07d0234ad3`) tracks guard-effect quality impact, runtime overhead, and memory overhead against silent gate/output shifts.

### Changed

- Guard policies and tier runtime configuration updated to support calibration and determinism flows.
- CLI commands (`run`, `verify`, `doctor`, `explain-gates`) extended with calibration and reporting surfaces.

- Expanded assurance docs for calibration, guard contracts, determinism, and BCA/bootstrap methods.

### Fixed

- Additional edge cases in report reporting, policy utilities, and guard analysis covered and hardened via new tests.

## [0.3.1] - 2025-12-10

### Added

- **INVARLOCK_SKIP_GUARD_METRIC_IMPACT_CHECK env var** - Skip guard metric impact measurement even with ci/release profiles for large models.
- **Configurable PM acceptance range** - Set via preset config or `INVARLOCK_PM_ACCEPTANCE_MIN/MAX` environment variables.
- **Comprehensive evidence pack guide** - New documentation at `docs/user-guide/evidence-packs.md`.

### Changed

- B200 validation scripts updated to v2.0.1 with improved cleanup traps and progress monitoring.

### Deprecated

- `INVARLOCK_TINY_RELAX` for PM acceptance - prefer `INVARLOCK_PM_ACCEPTANCE_MAX` and presets instead.

### Fixed

- **Memory leak in run.py reload fallback** - GPU memory is now freed before reloading models, preventing OOM on 70B+ runs.
- **B200 validation script bugs** - Fixed preset path resolution, model size detection, and error propagation in dynamic scheduling workers.

## [0.3.0] - 2025-12-05

### Added

- **Quantization-aware capabilities module** (`invarlock.adapters.capabilities`)
  - `ModelCapabilities` dataclass for declaring model properties
  - `QuantizationConfig` frozen dataclass for quantization metadata
  - `QuantizationMethod` enum (NONE, BNB_8BIT, BNB_4BIT, AWQ, GPTQ, ONNX)
  - `detect_quantization_from_config()` and `detect_capabilities_from_model()` helpers
- **Safe device movement** via `_safe_to_device()` in `HFAdapterMixin`
  - Prevents `.to()` calls on BNB/AWQ/GPTQ models that handle device placement internally
  - Fixes "`.to` is not supported for 8-bit bitsandbytes models" error
- **Pre-quantized checkpoint detection** in `hf_bnb_adapter`
  - `_detect_pre_quantized_bnb()` reads `config.json` to detect existing quantization
  - Prevents re-quantization when loading saved BNB checkpoints
- **Quantization-aware auto-adapter routing**
  - `_detect_quantization_from_path()` and `_detect_quantization_from_model()` in `auto.py`
  - Auto-routes to quantized HF adapters based on checkpoint metadata
- **Comprehensive adapter test coverage** (46 new tests)
  - `test_capabilities.py` - QuantizationMethod, QuantizationConfig, ModelCapabilities
  - `test_safe_device.py` - Safe device movement and capability detection
- **Observability module test coverage** (230 new tests across 6 files)
- **Test documentation** - README files for `tests/guards/` and `tests/observability/`

### Changed

- `hf_causal.py`: Uses `_safe_to_device()` instead of direct `model.to()` call
- `invarlock.plugins` AWQ adapter: Uses `_safe_to_device()` with AWQ capabilities
- `invarlock.plugins` GPTQ adapter: Uses `_safe_to_device()` with GPTQ capabilities

- Added quantized adapter section to `docs/reference/model-adapters.md`
  - BNB adapter usage and pre-quantized detection
  - AWQ adapter (Python 3.12 compatible)
  - GPTQ adapter (requires Python 3.10/3.11)
  - Quantization auto-detection flow

### Fixed

- BNB 8-bit model loading error when subject is a saved quantized checkpoint
- Empty sample handling in variance guard (`_safe_mean()` helper)

## Pre-public and import history

The published release history begins at `v0.2.0`, but the repository does not
contain a tagged `v0.1.0`. Git history shows two separate
`feat: initial public import` roots on December 1, 2025: `v0.2.0` is a
standalone one-commit public snapshot, while the continuing release line that
leads to `v0.3.0` and later starts from a separate public-import root. The two
public roots have no shared published predecessor, so no `v0.1.0` release is
represented here.

## [0.2.0] - 2025-12-01

First public GitHub and PyPI release snapshot.

### Added

- Core compare & evaluate pipeline and guard chain for edit‑agnostic robustness reports.
- Evaluation report schema v1 and CLI entry points (including `invarlock evaluate`).
- Torch‑optional core install with optional extras (e.g., `invarlock[hf]`, `invarlock[adapters]`).
- Initial documentation set: quickstart, user guides, and CLI reference.

### Changed

- Until 1.0.0, **minor** releases (0.x.y → 0.(x+1).0) may include breaking changes. Refer to the README and CLI help for the current surface and behavior.
