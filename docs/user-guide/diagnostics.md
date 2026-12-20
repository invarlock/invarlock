# Run optional diagnostics<span id="optional-diagnostics"></span>

> **User guide**
>
> **Outcome:** Measure numerical changes between two sets of arrays without
> changing the acceptance decision.
>
> **Audience:** Engineers investigating a conversion, quantization or other
> model change.
>
> **Prerequisites:** Fixed baseline and subject arrays and a record of how you
> obtained them.

Use `invarlock[diagnostics]` to investigate a change. You can attach the
canonical JSON observations to a paired evaluation for authenticated review.
The paired scorer and approved policy determine the verdict.

## Decide when to use diagnostics<span id="decide-whether-you-need-it"></span>

Start with the question you need to answer. Use `invarlock verify` to
check a policy decision. Use a diagnostic when you have the inputs needed
to investigate a specific change.

| Question | What to retain |
| --- | --- |
| Did a conversion change the matrix? | Aligned arrays or the same predefined slice on both sides. A shared spectrum can hide a change in direction. |
| Did the numerical range change? | The original values, units and population or sample convention. |
| Did the router send tokens to different experts? | Token positions, expert identities and effective weights in the same layer. |
| Did a capacity limit drop assignments? | The gates before and after admission, before any renormalization. |
| Did rounding or addition change an output? | Values on both sides of rounding, or integer terms in the order the accumulator receives them. |
| Did two changes interact? | [Four matched settings](#compare-two-changes-across-four-settings) with the same cases, targets and loss scale. |

Install the optional NumPy dependency with the core package.

```bash
python -m pip install 'invarlock[diagnostics]'
```

The caller collects these arrays. InvarLock can sign the resulting
observation with a native comparison. The signature binds the supplied
summary to the evidence. It cannot establish how the traces were collected.

## Available observations

The functions accept NumPy arrays or array-like numeric inputs. They reject
empty, nonnumeric, non-finite or oversized inputs with `DiagnosticInputError`.
Each array can contain up to 5,000,000 values. Overflow uses integer terms.
Routing uses integer expert IDs and permutations use integer indices.
Other numeric values use `float64`. The size
limit bounds allocations. Exact SVD or eigenvalue decomposition can still
be expensive at that limit.

Use numeric values for measurements and expert IDs. The diagnostics reject
booleans, including flags mixed with numbers in lists, tuples or array rows.
For example, `[127, True]` raises `DiagnosticInputError` in the overflow
diagnostic. If you convert the list to an integer array first, it becomes
`[127, 1]` and the original flag is indistinguishable from an increment.

The diagnostics raise `DiagnosticInputError` if a NumPy mask marks any value
as missing. This includes masked rows in a list or tuple. Resolve missing
measurements before calling a diagnostic and preserve alignment across paired
inputs. Converting a masked array to a plain array can silently expose the
data stored under its mask. If no entries are masked, the same input rules
apply as for a plain array.

For rounding inputs, matrices with a requested rank limit, routing weights,
gate weights and expert output norms,
supply integers only in the inclusive range −2^53 to 2^53. The check also
applies to integers mixed with floats in a list or tuple, including
integers in scalar tensors. If you convert the input to a floating-point
array first, any precision already lost during that conversion cannot
be recovered.

| Function and result | Required input |
| --- | --- |
| `spectral_observation` → `SpectralObservation` | A matrix with at least one row and one column |
| `rmt_observation` → `RmtObservation` | A matrix with at least two rows and one varying column |
| `variance_observation` → `VarianceObservation` | An array with at least one dimension. The calculation flattens it. |
| `moe_drop_observation` → `MoeDropObservation` | Token-by-slot gate matrices before and after admission. Optional output norms use the same slots. |
| `moe_routing_observation` → `MoeRoutingObservation` | Expert IDs and weights for each side. Match token order and expert identities. Slot counts may differ. |
| `rounding_observation` → `RoundingObservation` | Two arrays of the same shape in the same units. A scalar alone is invalid. |
| `overflow_observation` → `OverflowObservation` | Integer terms that fit `int64`, ordered along the last axis. Choose a signed accumulator width from 2 to 64 bits. |

Expert IDs and overflow terms can mix Python and NumPy integers. Pass
the original integer sequence or an integer array. Converting mixed
integers to a floating-point array first can lose precision. These inputs
reject floats and booleans.

Catch `DiagnosticInputError` when a caller needs to distinguish an invalid
investigation input from an unexpected implementation failure:

```python
from invarlock.diagnostics import DiagnosticInputError, rmt_observation

try:
    observation = rmt_observation([[1.0], [1.0]])
except DiagnosticInputError as exc:
    print(f"diagnostic input rejected: {exc}")
```

### Summarize singular values<span id="singular-value-summary"></span>

`spectral_observation` uses a full floating-point singular value decomposition
of one finite matrix. The returned summary includes the largest and
smallest singular values.

```python
import json

import numpy as np
from invarlock.diagnostics import spectral_observation

matrix = np.diag([3.0, 1.0])
observation = spectral_observation(matrix)

assert observation["status"] == "observation"
print(json.dumps(observation, indent=2, sort_keys=True))
```

Rank counts singular values strictly above the largest singular value times
the larger matrix dimension times float64 machine epsilon. The condition
number is `null` when the smallest singular value is at or below that cutoff.

For very small inputs, the diagnostic rescales a private copy before computing
rank, stable rank and condition number. It reports singular values and
`frobenius_norm` in the original units. A positive minimum can therefore round
to zero in the report even when the matrix has full numerical rank. The input
digest still identifies the original float64 matrix.

This describes the supplied matrix and cannot establish model quality. For
large matrices, consider a fixed slice or projection if a full SVD would be
too expensive. Record that choice.

### Estimate the error of a linear bottleneck

If two unrestricted linear maps replace one matrix, the width between them
limits the rank of their product. For a proposed width `k`, the best possible
absolute Frobenius error in exact arithmetic is the square root of the sum of
squares of the singular values after the first `k`. Truncating the SVD attains
this error. Use the full matrix in the original units and compare the estimate
with a separately chosen Frobenius error budget before training.

```python
import numpy as np
from invarlock.diagnostics import spectral_observation

matrix = np.diag([8.0, 4.0, 3.0])
budget = 4.0
one = spectral_observation(matrix, rank_limit=1)
two = spectral_observation(matrix, rank_limit=2)
assert one["minimum_frobenius_error"] == 5.0  # sqrt(4**2 + 3**2)
assert one["minimum_frobenius_error"] > budget
assert two["minimum_frobenius_error"] == 3.0 < budget
```

`rank_limit` must be a Python integer from zero through the smaller matrix
dimension. The input digest binds this limit and the original float64 matrix.
The calculation reuses the singular values before applying the numerical
rank cutoff. Float64 results can lose precision for ill-conditioned matrices.
Treat near-budget results and tiny or zero tails as estimates.

The width-one estimate exceeds this budget. A width of two leaves room for
approximation error, but additional constraints on the factors may increase
it. The calculation assumes a single linear path. A skip connection or
nonlinear operation changes that assumption. Matrix error alone cannot
predict behavior on evaluation cases.

### Check covariance with the Marchenko–Pastur reference<span id="covariance-and-marchenko-pastur-reference"></span>

`rmt_observation` excludes constant columns, standardizes the remaining columns
by population standard deviation and computes covariance eigenvalues.
For `n` samples and `p` varying features, the Marchenko–Pastur reference
edges are `(1 - sqrt(p/n))**2` and `(1 + sqrt(p/n))**2`. The count above the
upper edge uses a strict comparison.

For closely spaced values, centering differences from the column minimum
preserves variation that a rounded mean can hide. The calculation rescales
columns with nonzero subnormal variance before standardizing them. Recomputing
an older observation can change eigenvalues and counts above the edge.
The input digest still identifies the original matrix.

```python
import numpy as np
from invarlock.diagnostics import rmt_observation

samples = np.array(
    [
        [0.0, 1.0, 2.0],
        [1.0, 2.0, 3.0],
        [2.0, 3.0, 5.0],
        [3.0, 5.0, 8.0],
    ]
)
observation = rmt_observation(samples)
assert observation["status"] == "observation"
```

Both methods compare each column's minimum and maximum after conversion to
`float64`. Equal values count as constant, even when averaging them would
introduce a rounding error. The input digest still includes those columns.
If a varying column's computed deviation is zero or non-finite, the function
raises `DiagnosticInputError`. Check the column's units and scale before
retrying.

The theoretical edges rely on idealized independent-sample assumptions. They
are reference values, not anomaly thresholds. Correlated activations, chosen
layers, preprocessing, and low sample counts can all dominate the result.

### Bound the covariance allocation

The default `method="covariance"` retains the original feature-covariance
calculation and result fields. Both methods check `max_gram_bytes` before
allocating the square Gram matrix. The default budget is 128 MiB. The square matrix needs
`8 * dimension**2` bytes, so the default fits a dimension of 4,096. A caller
can supply a positive integer byte budget. Inputs previously accepted above this
allocation now raise `DiagnosticInputError`, even if they fit the separate
five-million-value limit. Choose a smaller input, explicitly select
`smaller_gram`, or approve a larger budget for the available resources.
This bounds that matrix alone, not peak
process memory or decomposition workspace.

For wide inputs, explicitly select the smaller Gram calculation:

```python
import numpy as np
from invarlock.diagnostics import rmt_observation

samples = np.tile([[-1.0], [1.0]], (8, 64))
observation = rmt_observation(samples, method="smaller_gram")
assert observation["gram_dimension"] == 16
assert observation["gram_matrix_bytes"] == 2048
assert observation["empirical_eigenvalue_min"] == 0.0
```

For `n` samples and `p` varying features, this method decomposes an
`n` by `n` matrix when `p > n`; otherwise it uses the feature covariance.
The full covariance's omitted zero eigenvalues still determine its minimum,
and the fraction above the edge still uses all `p` varying features.
The result identifies `column_standardized_smaller_gram_eigh` and adds
`gram_dimension`, `gram_matrix_bytes` and `minimum_upper_edge_distance`.

The two calculations have the same nonzero eigenvalues in exact arithmetic.
Floating-point differences can change the strict count above a reference edge.
The distance field reports the smallest absolute distance to the upper edge,
including omitted zeros. A small gap helps identify numerical sensitivity; it
is neither an error bound nor a significance level. No tolerance is applied to
the count. Keep the method and numerical environment with the result; do not
silently replace a historical observation with a newly calculated one.

### Compare aligned arrays directly

Separate summaries can miss changes in matrix action. Retain both input
observations and also summarize `subject - baseline`:

```python
import numpy as np
from invarlock.diagnostics import spectral_observation

baseline = np.array([[0.0, 2.0], [0.0, 0.0]])
subject = np.array([[2.0, 0.0], [0.0, 0.0]])
# The caller must establish identical row and column meanings on both sides.
assert baseline.shape == subject.shape
left = spectral_observation(baseline)
right = spectral_observation(subject)
change = spectral_observation(subject - baseline)
relative_change = (
    change["singular_value_max"] / left["singular_value_max"]
    if left["singular_value_max"] > 0 else None
)
assert left["singular_value_max"] == right["singular_value_max"] == 2.0
assert change["singular_value_max"] > 2.8
```

Equal shapes do not establish alignment. Retain the row/column identities,
selection, ordering and preprocessing separately. A basis change or permutation
can create a large difference while preserving model behavior. A zero baseline
has no defined relative change; report `null`, not an infinite value. Use finite
float arrays before subtraction so integer arithmetic cannot wrap; the diagnostic
rejects non-finite differences. Neither norm is a quality verdict.

Covariance eigenvalues also omit feature orientation. For a small, fixed set of
aligned features, compare the covariance matrices themselves. The following
correlation recipe requires every selected feature to vary on both sides:

```python
import numpy as np
from invarlock.diagnostics import spectral_observation

baseline = np.array([[-1., -1.], [1., 1.], [-1., 1.], [1., -1.]])
subject = baseline.copy()
subject[:, 1] += 0.5 * subject[:, 0]
assert baseline.shape == subject.shape
assert baseline.shape[1] <= 256  # Fixed feature selection bounds this recipe.


def correlation(values):
    if np.any(values.min(axis=0) == values.max(axis=0)):
        raise ValueError("each selected feature must vary")
    centered = values - values.mean(axis=0)
    scale = np.sqrt(np.mean(centered * centered, axis=0))
    if not np.isfinite(scale).all() or np.any(scale == 0):
        raise ValueError("selected features must have finite, nonzero deviation")
    standardized = centered / scale
    return standardized.T @ standardized / len(values)


change = spectral_observation(correlation(subject) - correlation(baseline))
assert change["frobenius_norm"] > 0.0
```

For raw population covariance, omit division by `scale` and use centered values
in the matrix product. Raw covariance retains scale changes; correlation removes
each feature's scale. Declare this choice and the selected feature identities
before comparison. Never drop a different set of columns on each side. This
small-matrix recipe has quadratic feature cost; it does not inherit the smaller
Gram method's memory saving. Report its input digests and preparation alongside
the change observation.

### Check a declared channel permutation

A channel reorder can preserve a layer's output when the following weight
matrix uses the same order. Obtain the mapping independently from the change
specification. At candidate position `j`, `permutation[j]` names the original
position on the chosen axis. The helper never searches for a better match.

```python
import numpy as np
from invarlock.diagnostics import rounding_observation

hidden = np.array([[2.0, 3.0, 5.0], [-1.0, 0.0, 4.0]])
weights = np.array([[3.0], [1.0], [-2.0]])
order = [2, 0, 1]
candidate = hidden[:, order]
rewired = weights[order, :]
aligned = rounding_observation(weights, rewired, axis=0, permutation=order)
assert aligned["unaligned_changed"] == 3 and aligned["changed"] == 0
assert np.array_equal(candidate @ rewired, hidden @ weights)

# The same reorder with the original downstream wiring changes the output.
missed = rounding_observation(weights, weights, axis=0, permutation=order)
assert missed["unaligned_changed"] == 0 and missed["changed"] == 3
assert not np.array_equal(candidate @ weights, hidden @ weights)
```

Supply both `axis` (a nonnegative Python integer) and `permutation` (a
one-dimensional list or array containing every valid index exactly once).
Both tensors must have the same shape. `unaligned_changed` counts differences
before reordering. The ordinary error fields measure candidate minus aligned
reference in the original units. The input digest binds both original arrays,
the axis and the mapping. Retain the order alongside `permutation_sha256`.
Repeated values can hide a wiring error. Check every connected operation and
evaluate the actual candidate before drawing conclusions about behavior.

### Measure scalar variance<span id="scalar-variance-summary"></span>

`variance_observation` reports population and sample variance for a finite
sequence:

```python
from invarlock.diagnostics import variance_observation

observation = variance_observation([0.9, 1.0, 1.1, 1.2])
assert observation["status"] == "observation"
```

For identical `float64` values the mean is the repeated value and population
variance is exactly zero. Sample variance is also zero for two or more
identical values and remains `None` for a single value.

When values have the same sign and their magnitudes are within a factor
of two, the diagnostic computes variance from differences relative to the
minimum. This preserves small differences even if the reported mean rounds
to one of the input values. For example, the population variance of
`[2**52, 2**52 + 1]` is `0.25` even though the midpoint cannot be represented
in `float64`. Recomputing an older report can also change the last few
digits of variance or standard deviation for ordinary inputs.

If summing nearly equal values puts the mean outside the input range, the
diagnostic recovers it by adding the average difference to the minimum.
For example, the mean of `[0.09999999999999999, 0.1, 0.1]` rounds to
`0.1`. Older reports can show `0.10000000000000002`, above the largest
input. For closely spaced values this correction preserves means already
in range. With both signs present, more accurate summation keeps small
residuals such as the `1` in `[1e16, 1, -1e16]`. The mean is one third.
Large arrays of mixed signs and signed rounding errors use block sums
when the values can be split into exactly representable parts. A wider
range can require a slower sum over the original values. The choice is
automatic and leaves the input digest unchanged.

For very large inputs the diagnostic scales the deviations before squaring
them and restores the scale after division. For example, with
`x = 2.0**512`, the square of `x` overflows, but the population variance of
`[-x, 0.0, 0.0, x]` is `2.0**1023`. Near the upper limit of `float64` the
diagnostic checks the result using exact ratios of the input floats. This
can take longer for large arrays. If either required variance overflows,
`DiagnosticInputError` identifies the affected statistic.

For a very small range, the diagnostic scales the differences up before
squaring them. It converts variance and standard deviation back to the
input scale separately. For example, `[0.0, 2.0**-600]` has a population
standard deviation of `2.0**-601` even though both variances round to zero
in `float64`. Use the reported standard deviation directly. Taking the
square root of the rounded variance loses this information. The exact
calculation near a rounding boundary can take longer on large arrays.

Choose the population or sample interpretation before comparing outputs. A
variance change alone does not identify its cause and is not an InvarLock
policy failure.

### Compare mixture-of-experts routing

Use `moe_routing_observation` on paired dispatch records from one layer.
Supply one row per real token in the same order on both sides. Remove
padded tokens first. Expert IDs must identify the same experts across
both records, even if the implementation reordered its storage.

Each row contains the selected expert IDs and their effective weights.
Different slot counts are allowed. A zero weight is inactive. For an
unused slot you may pair ID `-1` with weight zero. Other IDs must be
integers from zero through `num_experts - 1`. Active IDs must be unique
within a row. Weights are finite and nonnegative. The observation
preserves their scale, including partial losses without renormalization.

```python
from invarlock.diagnostics import moe_routing_observation

routing = moe_routing_observation(
    reference_ids=[[0, 1], [0, 1], [1, -1]],
    reference_weights=[[0.75, 0.25], [0.5, 0.5], [1.0, 0.0]],
    subject_ids=[[1, 0], [0, 1], [-1, -1]],
    subject_weights=[[0.25, 0.75], [0.25, 0.75], [0.0, 0.0]],
    num_experts=2,
    capacity=2,
)
assert routing["changed_assignment_tokens"] == 1
assert routing["weight_only_tokens"] == 1
assert routing["newly_unrouted_tokens"] == 1
assert routing["reference_excess_assignments"] == 1
assert routing["subject_excess_assignments"] == 0
assert routing["last_token_weight_l1"] == 1.0
```

Here the last row is the last token of one sequence. If you concatenate
many sequences, `last_token_weight_l1` describes only the last row of the
combined input. For one final-token statistic per request, keep request
boundaries and compute the summary separately for each request.

The first token merely changes slot order. The second keeps both experts
with new weights. The third loses its only active expert. Interpret the
result using these distinctions.

- `removed_assignments` and `added_assignments` count token and expert
  pairs. A replacement counts once in each direction. `missing_fraction`
  divides removals by active reference assignments. The final row has
  its own fraction. A fraction is `null` when its denominator is zero.
- Weight distances sum absolute changes over aligned expert IDs per
  token, with absent weights treated as zero. The result gives the
  mean, maximum and final token distance. Comparisons use exact
  differences after conversion to float64.
- A token with no active expert has no positive gate weight. `newly_unrouted_tokens`
  counts only rows that previously had a contribution.
- Expert load counts active assignments. `expert_load_l1` sums absolute
  load changes across experts. Each side also reports its peak load.
  For one capacity group, pass the nonnegative integer limit per expert.
  Each side then reports the sum of counts above the limit. With no
  capacity these fields are `null`. A final trace alone cannot reveal
  whether missing assignments were dropped for capacity reasons.

The input digest binds all four normalized arrays in supplied order,
the expert count and capacity. A harmless slot permutation can change
the digest while preserving all routing measurements. The observer
accepts up to 5,000,000 experts and uses sparse assignment keys. Keep
the layer, token order, expert mapping and capacity group with the
inputs. Compare output quality separately through paired evaluation.

### Measure capacity drops

Capture one layer immediately before and after admission. Keep the same
token and expert slot order, omit padding and record rejected slots as
zero before any renormalization. Each retained weight must be unchanged.
Supply gates in [0, 1]. The observer preserves the model's gate scale.

```python
from invarlock.diagnostics import moe_drop_observation

drops = moe_drop_observation(
    [[0.75, 0.25], [0.5, 0.5]],
    [[0.75, 0.0], [0.5, 0.5]],
    expert_output_l2=[[0, 4], [0, 0]],
)
assert drops["lost_gate_mass"]["total"] == 0.25
assert drops["dropped_output_l2"]["total"] == 4.0
assert drops["weighted_output_l2"]["total"] == 1.0
```

For each token the observer sums rejected weights, rejected expert output
norms and the products of weights and norms. Each summary gives the total,
mean, maximum and final token value. The weighted sum is an upper bound on
the magnitude of the missing contribution in exact arithmetic. Two equally
weighted opposite vectors can sum to zero even when that bound is large.
To measure cancellation, retain the norm of the weighted vector sum as well.
The individual norms alone cannot recover it.

If the product of a gate weight and a norm is too small to represent,
the observer adds the products as integers in a common unit and rounds
each summary value once. This preserves contributions that become
measurable together. Ordinary inputs use the faster array calculation.

For output magnitudes, evaluate the rejected experts separately on the
same hidden states. Pass their L2 norms before gating. Retained slots may
contain zero. Omit `expert_output_l2` to avoid this extra inference work.
Both output summaries then return `None`. These measurements describe a
local drop. Check downstream loss separately.

**How many tokens lost a route?** A token can lose several assignments and
still receive an expert output. With drops as the only change, compare the
same layer immediately before and after admission. Use
`changed_assignment_tokens` for rows that lost any route and
`newly_unrouted_tokens` for rows that lost their last active route.

Here four rejected assignments affect either two or three tokens. Both
patterns lose the same total gate mass and leave every token routed.

```python
import numpy as np

from invarlock.diagnostics import moe_drop_observation, moe_routing_observation


def affected_tokens(rejected_rows):
    ids = np.tile(np.arange(4), (4, 1))
    gates = np.full((4, 4), 0.25)
    sent = gates.copy()
    sent[rejected_rows, np.arange(4)] = 0  # One rejection per expert.

    loss = moe_drop_observation(gates, sent)
    assert loss["dropped_assignments"] == 4
    assert loss["lost_gate_mass"]["total"] == 1.0

    routes = moe_routing_observation(ids, gates, ids, sent, num_experts=4)
    assert routes["newly_unrouted_tokens"] == 0
    return routes["changed_assignment_tokens"]


assert affected_tokens([0, 0, 1, 1]) == 2
assert affected_tokens([0, 0, 1, 2]) == 3
```

If expert IDs are unavailable, count the rows where at least one positive
gate became zero. Across separate model runs, additions and replacements
also count as assignment changes. Those changes alone cannot establish
capacity loss.

**How many distinct positions lost a route across layers?** A position
can lose routes in several layers. Within one run, identify each position
by its request ID and original token index. A vocabulary ID alone cannot
distinguish repeated tokens. Match rows before and after admission within
each layer, then take the union of affected positions across layers.

```python
import numpy as np

from invarlock.diagnostics import moe_drop_observation


def affected_positions(keys, before, after):
    moe_drop_observation(before, after)
    lost = ((before > 0) & (after == 0)).any(axis=1)
    return {key for key, hit in zip(keys, lost, strict=True) if hit}


a, b, c = ("req1", 0), ("req1", 1), ("req2", 0)
gates = np.full((3, 2), 0.5)
sent = np.array([[0.5, 0], [0, 0.5], [0.5, 0.5]])
early = affected_positions([a, b, c], gates, sent)
later = affected_positions([c, a, b], gates, sent)

assert len(early) + len(later) == 4
assert early & later == {a}
assert early | later == {a, b, c}
```

Here the second layer processes the rows in a different order. Four
losses affect three positions. Per-layer totals alone cannot recover
the overlap.

### Measure rounding error and signed overflow<span id="rounding-error-and-signed-overflow"></span>

Keep the values before and after rounding in the same units. Measure them
before accumulation so an overflow cannot dominate the rounding error.
For example, the following multiplication outputs use a grid with four
fractional bits. Each row feeds a separate 8-bit accumulator.

```python
import numpy as np
from invarlock.diagnostics import overflow_observation, rounding_observation

products = np.array([[7.93, 0.06, -0.06], [0.5, 0.25, -0.5]])
terms = np.rint(products * 16).astype(np.int64)
rounding = rounding_observation(products, terms / 16)
overflow = overflow_observation(terms, bits=8)
assert rounding["changed"] == 3
assert 0 < rounding["rmse"] < 1 / 32
assert overflow["overflow_additions"] == 2
assert overflow["net_wrapped"] == 0
```

`rounding_observation` reports the count of changed values, signed mean
error (rounded minus reference), maximum absolute error and root mean square
error. It sums signed differences before scaling for the root mean square
so that large opposing errors do not hide a small residual. The input
digest covers both normalized arrays in order. The caller
chooses the reference and rounding rule. Differences can also reflect any
other changes between the supplied arrays.

`overflow_observation` starts each sum at zero and measures signed
two's complement wraparound. Supply the integer increments in accumulator
units before each addition. In the first row above, adding 1 to 127 gives
−128. Adding −1 brings the accumulator back to 127. Both additions overflow
even though the final result agrees with the exact sum.

`overflow_rate` divides overflowing additions by all additions, counting a
single addition once even when it crosses several boundaries. `net_wrap_rate`
divides the number of final sums that differ from their exact sums by the
number of accumulators. The digest covers the normalized terms and bit width.
Use this observation only for wrapping arithmetic. Saturating addition,
clipping and floating-point overflow have different behavior. A final output
tensor alone cannot reconstruct the addition sequence.

**Check how the operator rounds ties.** Two operators can have identical
error summaries even when they round halfway values differently. If the
specified rule is round to nearest with ties to even, compare the operator's
outputs directly with the expected rounded values. Here the grid spacing
is one and the example outputs round ties away from zero.

```python
import numpy as np
from invarlock.diagnostics import rounding_observation

tie_inputs = np.array([-1.5, -0.5, 0.5, 1.5])
expected = np.rint(tie_inputs)
observed = np.array([-2, -1, 1, 2])

for outputs in (expected, observed):
    errors = rounding_observation(tie_inputs, outputs)
    assert errors["changed"] == 4
    assert errors["mean_error"] == 0
    assert errors["max_abs_error"] == errors["rmse"] == 0.5

comparison = rounding_observation(expected, observed)
assert comparison["changed"] == 2
assert tie_inputs[expected != observed].tolist() == [-0.5, 0.5]
```

Both rules move every input by half a step. Only the two middle values
disagree with the specified rule. This comparison checks the supplied
values before accumulation or clipping.

## Compare two changes across four settings

Test the unchanged control, A alone, B alone and both changes together.
Keep the inputs, targets, scoring rule and other settings fixed. Choose a
review limit in advance. A case reaches it at equality. Only a case below
the limit in the first three settings can cross it solely in the joint run.

This standard-library recipe takes `(case_id, target, loss)` rows. Use a
stable ID and the exact reference text or a digest of the input and target.
Supply a loss or a loss increase relative to one shared reference. Use finite
integers or floats throughout. The calculation uses their decimal spellings
so it adds no further rounding error.

```python
from fractions import Fraction
from math import isfinite


def paired_settings(control, a_only, b_only, joint, *, limit):
    def number(value):
        if type(value) is int:
            return Fraction(value)
        if type(value) is not float or not isfinite(value):
            raise ValueError("Expected a finite loss or limit")
        return Fraction(str(value))

    limit = number(limit)
    settings = []
    for rows in (control, a_only, b_only, joint):
        cases = {}
        for case_id, target, loss in rows:
            if not all(isinstance(s, str) and s.strip() for s in (case_id, target)):
                raise ValueError("Each case needs a nonempty ID and target")
            if case_id in cases:
                raise ValueError(f"Duplicate case {case_id}")
            cases[case_id] = target, number(loss)
        if not cases or (settings and cases.keys() != settings[0].keys()):
            raise ValueError("All four settings need the same nonempty case set")
        settings.append(cases)

    result = {}
    for key in sorted(settings[0]):
        if len({cases[key][0] for cases in settings}) != 1:
            raise ValueError(f"Target differs for case {key}")
        base, a, b, both = (cases[key][1] for cases in settings)
        result[key] = {
            "joint_only": max(base, a, b) < limit <= both,
            "interaction": (both - a) - (b - base),
        }
    return result


cases = paired_settings(
    control=[("x", "yes", 0), ("y", "no", 0)],
    a_only=[("x", "yes", 0.1), ("y", "no", 0.05)],
    b_only=[("y", "no", 0.05), ("x", "yes", 0.2)],
    joint=[("x", "yes", 0.3), ("y", "no", 0.2)],
    limit=0.3,
)
assert cases["x"]["joint_only"] and cases["x"]["interaction"] == 0
assert not cases["y"]["joint_only"] and cases["y"]["interaction"] == Fraction(1, 10)
```

In these synthetic cases, two additive losses reach the limit for `x`.
For `y` the joint loss exceeds the additive prediction by 0.1 but stays
below the limit. Positive interaction means extra loss on this scale.
The contrast depends on the chosen scale and can include run variability.
Retain repeated measurements separately. This check supplies no uncertainty
estimate and makes no change to the acceptance policy.

## Validate an observation

Check the status, units, selection and alignment before interpreting a
result. A successful diagnostic returns `status: observation`. Check the
documented meaning of any `null` value. For example, one value has a
population variance of zero and no sample variance.

Retain the original arrays or a digest and a location from which you can
recover them. Repeat the measurement with the same method and numerical
environment. If the JSON changes, compare input digests, versions and
operation order before interpreting the difference. Preserve the original
observation and any signed receipt.

## Attach an authenticated observation

Create the diagnostic result, write its canonical JSON, and name it in a native
v1 evaluation request. Captured v2 requests do not accept this `observations`
field:

```python
from pathlib import Path

from invarlock.diagnostics import (
    canonical_observation_bytes,
    spectral_observation,
)

observation = spectral_observation([[3.0, 0.0], [0.0, 1.0]])
Path("observations").mkdir(exist_ok=True)
Path("observations/subject-spectral.json").write_bytes(
    canonical_observation_bytes(observation)
)
```

```yaml
observations:
  - id: subject-spectral
    kind: spectral
    scope: subject
    path: observations/subject-spectral.json
```

For native pack-v1 evidence, `invarlock evaluate` binds the observation to the
comparison, schedule, policy, and both artifact identities, includes its digest
in the signed manifest, and places it under `observations/`. Strict verification
rejects malformed, non-canonical, unbound, or tampered observations. The
verification JSON lists the authenticated observation ID, kind, scope, and digest.
Reports place the payload under **Authenticated observations** and state that it is outside
the acceptance calculation.

Native judge requests retain these observation payloads inside
`native_capture.json` under their separate signed judge envelope. Use the
[judge evidence contract](../reference/judge-measurements.md) for that layout
and its recipient verification.

Absence is valid. Adding a JSON file after publication still violates the
bundle's closed inventory and fails strict verification.

For each observation, retain the following provenance with the surrounding
investigation record:

- the exact input array or a content digest and stable locator;
- how the array was selected, reshaped, standardized, or projected;
- package and NumPy versions;
- the observation JSON; and
- the interpretation, clearly separated from the verified decision.

When diagnostic work leads to a new acceptance rule, define and calibrate that
rule outside the current bundle, review it, then create a new versioned policy
and a new evidence transaction. Do not reinterpret an existing signed receipt.

## References and next steps<span id="next-step-and-upstream-references"></span>

- [NumPy singular-value decomposition](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html)
  describes the underlying numerical operation.
- [NumPy variance](https://numpy.org/doc/stable/reference/generated/numpy.var.html)
  documents population and degrees-of-freedom conventions.

Continue with [Set the schedule and policy](schedule-and-policy.md) for the canonical
acceptance decision and
[Verify evidence and receipts](evidence-and-verification.md) for immutable output
handling.
