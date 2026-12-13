# Documentation development

The documentation is a tested product surface. Maintained Markdown spans the
MkDocs site, repository entry points, first-party provider documentation, public
evidence guidance, scripts, examples, tests, and GitHub contribution templates.

> **Reference**
>
> **Surface:** Local docs build, lint, spelling, navigation, links, and rendered-math behavior
>
> **Stability:** Make targets are maintained contributor interfaces; visual theme internals may evolve
>
> **Use this page when:** Editing documentation, reviewing a docs-only change, or reproducing the documentation CI gate

## Authoritative commands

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
The core coverage job runs these tests on pull requests.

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
job runs this check; to run it on a branch manually:

```bash
gh workflow run docs-ci.yml --ref staging/next -f external_links=true
```

The check fails on unreachable destinations and link warnings, including
redirects. Review the reported response before changing a link: a rate limit or
temporary upstream failure is not proof that its URL is obsolete. Sitemap
publication and browser-executed JavaScript requests are outside this navigation
crawl.

## Offline build versus browser rendering

MkDocs builds the site without fetching remote content. The generated pages
reference MathJax from jsDelivr for browser-side equation rendering. Therefore:

- prose, code, navigation, tables, images, and raw TeX remain available in a
  fully offline browser;
- equations render typographically only when the browser can load that pinned
  MathJax URL or an operator supplies an approved local mirror; and
- a successful offline build does not prove that a deployed browser may reach
  the CDN.

Do not weaken content-security policy or grant broad network access merely to
render equations. Deployments requiring fully offline mathematical rendering
should mirror the pinned asset and review the resulting site change.

## Page-type contracts

Every MkDocs page under a typed section declares its reader contract near the
top. Use a standard Markdown blockquote with a bold page-type label and
bold field names. Separate each field with a quoted blank line so it stays a
distinct paragraph in both GitHub and the published MkDocs site:

| Directory | Required opener |
| --- | --- |
| `user-guide/` | Outcome, audience, prerequisites |
| `assurance/` | In plain language, question, decision use, evidence |
| `reference/` | Surface, stability, use-this-page-when |
| `security/` | In plain language, objective, assets or boundary, use-this-page-when |

For example:

```markdown
> **Assurance note**
>
> **In plain language:** Explain the supported result in ordinary terms.
>
> **Question:** State the question this page answers.
>
> **Decision use:** Explain how the reader can use the answer.
>
> **Evidence:** Identify the records or checks supporting the claim.
```

Use portable Markdown for content shared with GitHub. MkDocs-specific callout
syntax exposes its indented fields as code on GitHub; escaping the asterisks
also prevents bold labels. Keep literal Markdown examples inside fenced code
blocks. Test both renderers when changing shared page structure.

The opener does not replace the page body. A user guide must complete and
validate a task; reference must enumerate exact syntax and failure behavior;
assurance must connect claims to observable evidence and limits; security must
name adversaries, controls, residual risks, and response.

Describe the current repository state without calendar dates, dated status
updates or development history. Use Git history and the changelog to trace
changes. Keep public prose focused on the reader's task and supported behavior;
internal experiment logs do not belong in an interface reference.
Do not scatter publication-availability notices or hard-coded product pins across
guides. Follow [Matching wheels and examples](../user-guide/getting-started.md#matching-wheels-and-examples):
released wheels use their installed-version tag archive, and local wheels use
their exact build checkout. Preserve contract versions, dependency constraints,
historical evidence provenance, and v0.13 compatibility semantics.

## Links and versioned contracts

- Prefer relative links for pages and repository-owned assets in the same
  source tree.
- Link public standards and upstream runtime documentation directly.
- Treat links to mutable repository branches as source navigation, not a
  version guarantee. Installed contract copies and the selected release source
  remain authoritative.
- Keep diagrams accessible with `<title>`, `<desc>`, and meaningful surrounding
  alt text.
- When a command contains placeholders, label them and state what authority
  supplies the real value.

## Review checklist

Before accepting a documentation change:

1. compare every command and option with current `--help` or the public API;
2. verify fields against package-owned schemas and implementation replay;
3. run at least one literal user journey affected by the change;
4. check failure and recovery behavior, not only the successful path;
5. confirm all new pages are present in navigation;
6. inspect desktop and narrow layouts when visual structure changes; and
7. run `make docs-check` from a clean source tree.

A green build proves syntax and internal site consistency. It does not by
itself prove that claims match code; maintainers still need code-to-document
traceability and a behavior check.
