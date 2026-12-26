# Security Policy

## Supported Versions

The latest `0.1.x` release of `stateshear` receives security updates.

## Security Boundaries

- **`stateshear lint`** parses Python source via `ast.parse` only and never imports or executes target code. Deep AST recursion errors are caught and reported as `SS000`.
- **`stateshear verify *.npz`** loads archives strictly with `np.load(..., allow_pickle=False)` and validates numeric dtypes, shapes, and finiteness.
- **HTML reports** escape every user-supplied string via `html.escape`.

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories at
https://github.com/krishna-bairagi/stateshear/security/advisories/new.
