## What changed and why

<!-- Describe the change and the reason for it. -->

## Linked issue

Closes #

## Merge method

<!-- merge, squash or rebase, then why. Squash also needs a `Squash message:` line and a fenced block with the commit message. See CONTRIBUTING.md. -->

## Checks

See [verification commands](https://github.com/maltemindedal/scribe/blob/main/CONTRIBUTING.md#verification-commands).
Report the platform, failures and skips.

- [ ] `.agents/skills/verify-scribe/scripts/verify.sh all` (expect the server skip for #36)
- [ ] `.agents/skills/verify-scribe/scripts/verify.sh pr` (required, no skipped steps)
- [ ] Docs under `docs/` match any behaviour this PR changes.
