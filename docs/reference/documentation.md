# Documentation formats and checks<span id="documentation-development"></span>

> **Reference**
>
> **Surface:** Documentation builds, lint, spelling, navigation, links and
> rendering.
>
> **Stability:** The documented Make targets are maintained. Theme internals
> can change.
>
> **Use this page when:** Choosing a page format, editing a guide or
> reproducing the documentation checks.

These checks cover the MkDocs site, repository entry points, provider
documentation, evidence guidance, scripts, examples, tests and GitHub
contribution templates.

## Documentation commands<span id="authoritative-commands"></span>

| Command | Purpose | Network requirement |
| --- | --- | --- |
| `make docs-check` | Evaluator matrix, Markdown lint, spelling, public text and strict MkDocs build | None after repository dependencies are installed |
| `make docs-examples` | Run selected CLI and Python examples with development dependencies | Local fixtures and loopback only |
| `make docs` | Strict static-site build | None after dependencies are installed |
| `make docs-serve` | Local server on `127.0.0.1:8000` | None for local navigation |
| `make docs-live-fast` | CLI surface smoke plus the documentation gate | None after dependencies are installed |
| `make docs-external-links` | Strict site build and rendered-page link crawl | Network access to linked destinations |

Markdown lint, spelling and public text checks cover tracked Markdown across
the repository. The strict build covers the MkDocs site. Check relative links
in repository-only READMEs and examples separately.

Run `make docs-examples` from the repository root after changing a command,
fixture or expected result. The tests read selected blocks directly from the
guides, use disposable keys and check reports and receipts. They also check
expected nonzero exits, including an authenticated but inconclusive decision.
PR coverage runs these checks across `core`, `core-reporting`,
`core-evidence` and `runtime`. If a command fails in CI, use
`make docs-examples` to run the set locally.

Keep live collection, package installation, deployment and model downloads
out of this suite. For a mixed example, select only its offline steps. The
[distribution checks](release-verification.md) cover installed consumers.

Documentation CI also runs `npm ci` and `npm audit --audit-level=low` before
`make docs-live-fast`. Run both npm commands when reviewing the root lock.
The [Promptfoo SDK test](../security/dependency-audit.md#restricted-evaluator-images)
uses a separate lock and audit.

The external-link check serves the rendered site on loopback and follows
navigation links, including outbound URLs. Directory links resolve to index
pages as they do on the published site.
Canonical URLs use the published `latest/` directory. The weekly documentation
job runs this check. You can also start it manually on the staging branch.

```bash
gh workflow run docs-ci.yml --ref staging/next -f external_links=true
```

The check fails on unreachable destinations and warnings, including
redirects. Inspect the response before changing a link. A rate limit or
temporary outage can affect a valid URL. The crawl excludes sitemap
publication and requests made by browser scripts.

## Offline builds and browser rendering<span id="offline-build-versus-browser-rendering"></span>

MkDocs builds the site without fetching remote content. In an offline
browser, readers can still use prose, code, navigation, tables and local
images. Equations remain available as TeX. Typesetting requires the pinned
MathJax assets from jsDelivr or an approved local mirror. Check a page
with equations in the target browser after building the site.

Each page loads as a new document. MathJax typesets it once at startup.
If you change navigation or script loading, check that each formula has
one rendered expression and one accessible MathML representation. Running
a second pass over the same page can create extra keyboard stops.

Do not weaken content-security policy or grant broad network access merely to
render equations. Deployments requiring fully offline mathematical rendering
should mirror the pinned asset and review the resulting site change.

## Page-type contracts

Start each guide, assurance note, reference or security page with its `#`
title, a blank line and the blockquote for its directory. Use the exact
label and fields below, once each and in order. Keep each answer short.
Put background, diagrams and extra guidance after the block. The site
[overview](../README.md) helps readers choose a task and has its own layout.

Use a unique title in sentence case. Name the action in a user guide and
the subject in a reference, assurance note or security page. Add each
typed page to `mkdocs.yml` as a path under its section. The menu takes the
title directly from the page.

When a title changes, update links that name it. Keep the file path
when it still describes the topic and preserve existing fragment targets.
For example, `## New heading<span id="old-heading"></span>` keeps the old
bookmark. Leave no space before the span so GitHub and MkDocs agree on
the new fragment.

Keep the `>` on wrapped lines. Separate fields with a line containing
only `>` so each field renders as a paragraph on GitHub and in MkDocs.
Use bold for the labels. Keep examples of the markup inside fenced code
blocks. A MkDocs callout can appear as code on GitHub.

### User guide

In `user-guide/`, tell the reader what they can do and what they need.
Show the steps, the expected result and how to check it. Explain how to
recover or continue if a step fails.

```markdown
> **User guide**
>
> **Outcome:** Verify a pack
> and save a signed receipt.
>
> **Audience:** Release engineers
> receiving a comparison.
>
> **Prerequisites:** The pack,
> independent trust inputs,
> a matching verifier and a
> separate receipt signing key.
```

### Assurance note

In `assurance/`, explain what a result establishes. Show the rule, where
it is checked and which evidence a reviewer can inspect. Name assumptions
and what would invalidate the conclusion.

```markdown
> **Assurance note**
>
> **In plain language:** A valid
> receipt can record a rejection.
>
> **Question:** Did the comparison
> meet its policy?
>
> **Decision use:** Check the
> verdict before relying on it.
>
> **Evidence:** The policy,
> verified comparison and signed
> receipt.
```

### Reference

In `reference/`, specify the interface, defaults, allowed inputs, outputs
and failures. Show the smallest useful example. Identify any trust or
compatibility requirements that affect use.

```markdown
> **Reference**
>
> **Surface:** The command
> `invarlock verify`.
>
> **Stability:** The CLI is public.
> See installed help for options.
>
> **Use this page when:** Picking
> flags or reading an exit code.
```

### Security guidance

In `security/`, identify who could affect the system and which assumptions
you rely on. Connect each threat to its controls, residual risk and response.
Link to the relevant operating procedures.

```markdown
> **Security guidance**
>
> **In plain language:** Check who
> may sign the evidence.
>
> **Objective:** Reject signatures
> from unauthorized keys.
>
> **Assets or boundary:** The pack
> and approved signer fingerprint.
>
> **Use this page when:** Setting
> up independent verification.
```

### Check your page

Run `python -m pytest tests/docs/test_documentation.py -q` to check page
inventory and opening fields, including the examples above. Run
`make docs-check` for lint and the strict site build. Inspect the rendered
page at narrow and desktop widths.

Use one page title. Start sections at `##` and use `###` for parts of
that section. Keep sibling headings parallel. In a walkthrough, name the
action. In a lookup table or troubleshooting guide, name the setting or
symptom the reader will search for. Keep command names and error text
exact. Use the same term for the same concept across pages.

A glossary and a checklist can share an opening format while organizing
their contents differently.

Describe the current behavior and keep development history in the
changelog. State the limits of a claim next to the result. Keep internal
experiment logs out of public references.

Use the [matching source for each wheel](../user-guide/getting-started.md#matching-wheels-and-examples).
Released wheels use the installed version's tag archive. Local wheels use
their exact build checkout. Keep version selection in one place. Document
[supported formats](compatibility.md), dependency constraints and the origin
of recorded observations used in examples.

## Links and versioned contracts

- Prefer relative links for pages and repository-owned assets in the same
  source tree.
- Link public standards and upstream runtime documentation directly.
- Treat links to mutable repository branches as source navigation, not a
  version guarantee. Installed contract copies and the selected release source
  remain authoritative.
- Give each diagram a `<title>`, a `<desc>` and meaningful alt text at its
  point of use. Include the conclusion in the surrounding text. Make the
  full-size diagram available to readers who need to zoom in.
- Check table totals, units and chart labels against the source data. Link
  to the retained example or identify the numbers as illustrative. If the
  source is generated, update the generator and check its output.
- When a command contains placeholders, label them and state what authority
  supplies the real value.

## Review checklist

1. Compare each command and option with installed `--help` or the public API.
2. Check fields against the packaged schemas and replay behavior.
3. Run at least one affected example exactly as written. Check both success
   and a relevant failure, including recovery.
4. Check navigation, inbound links and old bookmarks after renaming a section.
5. At phone and desktop widths, enlarge the text and follow the links by
   keyboard. Make sure readers can reach the last column of wide tables and
   the end of long commands.
6. Run `make docs-check` from a clean source tree.

The build checks syntax and internal links. Use the example and its
outputs to verify the claims a reader will rely on.
