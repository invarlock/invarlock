# Acceptance checklist

> **Assurance note**
>
> **In plain language:** Verify the evidence, read the verdict and decide
> whether the comparison covers the proposed use.
>
> **Question:** Can I rely on this result for the change under review?
>
> **Decision use:** Complete the checks for your evidence type before
> recording a downstream decision.
>
> **Evidence:** Approved inputs, the unchanged evidence, the verification
> result, any required signed receipt and the owner's decision record.

[Plan the evaluation](#plan-the-evaluation) first.

- For a native comparison, [verify the evidence](#verify-native-evidence)
  and [interpret the result](#interpret-the-native-result).
- For a captured comparison, judge or combined evidence set, follow
  [the checks for that evidence type](#check-captured-and-judge-evidence).

Then [share and retain the evidence](#share-and-retain-the-evidence) and
[record the decision](#record-the-decision).

If a required check fails, preserve the result. Record any organizational
exception separately. An exception cannot turn a failed check into a pass.

## Plan the evaluation<span id="before-evaluation"></span>

- [ ] Identify the proposed change, suitable baseline, intended use and
      decision owner. Define which failures would prevent acceptance.
- [ ] Fix the dataset, revision, split, selection rules, expected answers,
      metric and thresholds before inspecting subject results. Record known
      coverage gaps and exclusions.
- [ ] Identify the sampling unit. Several questions can share a document
      or conversation. Retain source IDs and decide how to handle dependence.
- [ ] Specify any required [joint slices](../user-guide/captured-results.md#catch-regressions-with-joint-slices)
      in advance. Check the count and precision needed for each one.
- [ ] Fix retry, stopping and run-selection rules. Retain failed attempts
      and superseded results.
- [ ] Approve the applicable artifact, provider, runtime, network, plugin,
      device and decoding settings. Keep the evidence-signing and verifier
      keys separate.

## Verify native evidence<span id="verify"></span>

For native `invarlock/evidence-pack-v1`, use the following checks.

- [ ] Obtain approved policy bytes, both artifact-identity digests, the
      canonical schedule digest, both runtime digests and the evidence-signer
      fingerprint independently of the submission. Check current authorization
      and revocation status for both signing roles.
- [ ] Obtain the normalized-request digest when either provider is
      `llama_cpp` or `vllm_offline`. For other providers this pin is optional.
      Supplying it selects native receipt v2. Otherwise the receipt is v1.
- [ ] For a scorer extension, authorize its implementation, ID, version,
      descriptor and configuration independently for evaluation and replay.
- [ ] Run [`invarlock verify`](assurance-case.md#who-creates-verifies-and-reports-evidence) using
      either a recipient-owned `invarlock/trust-inputs-v1` profile or explicit
      inputs. Choose a new receipt path outside the pack.
- [ ] For acceptance require exit `0`, `ok: true`, `integrity_ok: true`,
      `assurance_status: verified`, `authenticity: pinned` and
      `policy_verdict: pass`. Exit `7` with intact evidence and a failed
      verdict is a verified rejection. See [result states](assurance-case.md#result-states).
- [ ] At handoff, [authenticate the receipt](../reference/reports.md#signed-verification-receipt)
      against the pack, approved anchors, verifier identity and key
      fingerprint. Include the expected trust-profile digest if a profile
      was used. Confirm both the receipt check's `ok` and the signed
      `statement["verdict"]["ok"]`. A rejection can have a valid signature.

## Interpret the native result<span id="interpret"></span>

Read the [decision rules](decision-semantics.md) for the signed report
version. Use the stored numbers for boundary checks. Rounded labels, charts
and suggested examples help explain the result.

| Native metric | What to verify |
| --- | --- |
| Exact match | The lower bound on the change in percentage points must meet `delta_min_pp`. Check literal equality, gains and losses. The McNemar probability is descriptive. |
| Normalized NLL | The upper bound on the ratio of mean losses per UTF-8 byte must meet `ratio_max`. Check that both sides scored the same continuations. The derived perplexity ratio has no policy threshold. |
| Deterministic extension | The lower bound on the change in percentage points must meet the pinned scorer policy. Check that the authorized scorer reproduced scores in `[0, 1]` twice. Higher is better. |

- [ ] Check the metric, interval method and threshold against the approved
      policy and confirm the report uses `invarlock/comparison-report-v3`.
- [ ] If sample qualification is present, check the minimum count, maximum
      width and their units. Both must pass. For exact match, any separate
      accuracy floor (`minimum_side_accuracy`) applies to **both** sides.
- [ ] Check whether an observed loss, a wide interval or an absolute floor
      explains a rejection. Record whether the result is close enough to a
      boundary to warrant an independently controlled rerun.
- [ ] Assess baseline suitability, selection bias and coverage of the
      intended tasks. A pass applies to the measured schedule.

## Check captured and judge evidence<span id="captured-and-judge-evidence"></span>

### Captured comparisons

- [ ] Pin the planned case set before collection when completeness against
      a plan matters. Both runs can omit the same case. See
      [pairing checks](pairing-and-replay.md#captured-records-and-judge-trials).
- [ ] Obtain independent digests of both complete runs and the normalized
      request, the approved policy and the expected evidence-signer
      fingerprint. Use the [captured handoff](../user-guide/captured-results.md#signed-handoff)
      with `invarlock/trust-inputs-v2` or the corresponding explicit inputs.
- [ ] Require exit `0`, `ok: true`, `integrity_ok: true`,
      `replay_status: completed`, `decision: pass` and `policy_verdict: pass`.
      Authenticate the v3 receipt with scope `captured_comparison` at handoff.
      A local replay-budget refusal can leave no receipt. Resolve the refusal
      before drawing a conclusion.
- [ ] Check every metric and slice. Inspect `missing_ids` and
      `scoring_assurance`. Replay recomputes scores from retained facts or
      aggregates `recorded` scores under approved provenance. Check external
      scoring quality separately.
- [ ] Review [shared source warnings](../reference/reports.md#investigate-the-observed-change).
      They leave the interval and verdict unchanged. For hosted runs, check
      the service descriptor and observation window. These do not identify
      hidden weights or guarantee future service behavior.

### Bounded judges

- [ ] Supply an independent `invarlock/judge-measurement-recipient-policy-v1`
      for the intended subject, required metric, signer identity and
      fingerprint, and `required_decision: pass`. Check the complete runs,
      case set, plan, measurements, analysis policy and result pins. Include
      `native_capture_sha256` for native judge evidence.
- [ ] Review the case-to-unit mapping against source provenance.
      Repetitions and unique labels alone cannot establish independence.
      Check trial coverage and the [statistical assumptions](../reference/judge-measurements.md#statistical-scope).
- [ ] Check `authenticated`, `replayed`, `verified` and `accepted` separately.
      Require `decision_role: required` and `decision: pass`. An advisory
      pass, regression or insufficient evidence cannot authorize acceptance.
- [ ] Retain the [judge verification result](../reference/judge-measurements.md).
      A signed judge receipt is optional locally. Obtain one to transport
      the verifier's signed result.

### Combined evidence sets

- [ ] Use the independent `invarlock/evidence-set-recipient-policy-v1` and
      the required component trust profiles. Confirm the eligible recomputed
      captured metrics and a required judge. Recorded scores and likelihood
      comparisons are outside this combination.
- [ ] Check the index, complete runs, case set and subject binding. Require
      `shared_inputs_verified`, acceptance of each component and `accepted`
      for the set. Keep both receipts in their own scopes. The
      [combined result](../reference/evidence-sets.md) is a local conjunction
      without a new signature or joint confidence guarantee.

## Check a portable acceptance attestation<span id="portable-acceptance-attestations"></span>

When receiving a native receipt v1 or v2 in an
[acceptance envelope](../reference/acceptance-attestations.md), also check
the current recipient requirements.

- [ ] Supply the recipient policy and trusted envelope keys. Authorize the
      embedded receipt verifier separately. Bind the subject by exactly one
      independently expected artifact digest or artifact path.
- [ ] Require `envelope_authenticated`, `receipt_authenticated`,
      `subject_bound` and `accepted`. Read `historical_technical_verdict`
      separately. Check allowed versions, countersigning and any profile pin.
- [ ] Check envelope age and evidence age separately. A new envelope cannot
      refresh an undated receipt. A configured evidence-age requirement
      fails without a receipt-authenticated time.
- [ ] Preserve the original receipt bytes. Use full pack verification to
      check the underlying evidence. The envelope signer supplies any
      additional source and metric context.

## Share and retain the evidence<span id="present-and-retain"></span>

- [ ] Keep the immutable evidence, original receipts and the decision
      record together, with new files outside the pack. Label reports and
      CI summaries as views of the result.
- [ ] When using [review tools](assurance-case.md#supplementary-review-and-corrections),
      retain case selection, scoring assumptions and diagnostic inputs.
      A targeted retest answers a narrower question than the full comparison.
- [ ] Document any new run, changed policy or correction separately.
      Preserve original attempts and link replacements. For an actual
      error, identify affected decisions and consumers and authenticate
      the [correction notice](../user-guide/hosted-service-requalification.md#correct-a-recorded-error)
      through an authorized channel.

## Record the decision<span id="minimal-decision-record"></span>

Keep the applicable fields beside the evidence. Use your review system
to sign this record if needed.

```text
Proposed change, intended use and decision owner
Evidence family, format, manifest digest and receipt digest
Comparison ID, policy digest and approval reference
Artifact, runtime, schedule and request identities
Complete runs, planned cases and service identity for captured inputs
Judge plan, unit mapping, measurement and analysis identities
Evidence-set index, policy and component decisions
Authorized signer and verifier identities and key fingerprints
Metric, scope, point value, interval, threshold and additional checks
Verification status, policy decision and failed checks
Known limitations, independent reruns and external attestations
Owner decision, time, exceptions and re-evaluation trigger
```

See the [assurance case](assurance-case.md) for the limits of a pass and
[security practices](../security/best-practices.md) for operational handling.
