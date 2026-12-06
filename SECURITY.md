# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in RMath, please report it responsibly.

**Do not disclose security vulnerabilities through public GitHub issues.**

Instead, please report them privately to: ayomideadediran45@gmail.com

Please include:
- Description of the vulnerability
- Steps to reproduce
- Potential impact
- Suggested fix (if any)

## Response

- You will receive an acknowledgment within 48 hours
- We will work with you to understand and address the issue
- A fix will be released as soon as possible

## Supported Versions

| Version | Supported |
|---------|-----------|
| 0.2.x | Yes |
| < 0.2 | No |

## Native Code Considerations

RMath is a compiled Rust extension. Security issues may include:
- Memory safety violations (Rust prevents most, but unsafe blocks exist)
- Panics that crash the Python process
- Numerical correctness issues leading to incorrect results

We take all of these seriously.
