# Security Policy

## Supported Versions

UBE is pre-release software. Security fixes are issued for the latest published
minor line only.

| Version | Supported |
|---|---|
| 0.7.x | ✅ |
| < 0.7 | ❌ |

## Reporting a Vulnerability

Please do **not** open a public issue for a security problem.

Report it privately through GitHub Security Advisories:

<https://github.com/aineurog/unified-backtesting-engine/security/advisories/new>

Include, where possible:

- the affected version (`python -c "import ube; print(ube.__version__)"`),
- a minimal reproduction,
- the impact you believe it has,
- any suggested fix.

You can expect an acknowledgement within a few business days. Once a fix is
released, we will credit you in the advisory unless you ask to stay anonymous.

## Scope

UBE runs entirely in-process on caller-supplied data. It does not fetch market
data, place live orders, or expose a network service. Security reports are most
relevant for input handling (for example malformed bars or configs that could
crash the process) and for anything that can cause code execution — notably
`BacktestResult.load()`, which uses `pickle` and must only be given trusted files.
