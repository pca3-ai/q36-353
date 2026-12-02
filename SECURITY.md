# Security policy

## Reporting

Use GitHub private vulnerability reporting. Open the repository's
**Security and quality** tab and select **Report a vulnerability**. Keep
vulnerability details out of public issues.
[GitHub's private reporting instructions](https://docs.github.com/en/code-security/how-tos/report-and-fix-vulnerabilities/report-privately)

q36-353 is provided as-is for education.

## Deployment boundary

The server is unauthenticated. It binds to `127.0.0.1` by default.
Non-loopback binding, including `--host 0.0.0.0`, exposes the endpoint to every
machine that can reach the selected port and is intended only for a trusted
network.

The product never executes client-provided tool definitions. It transports tool
calls and results only. Remote image URLs are rejected; API images must be PNG
or JPEG data URLs. The service supports one active inference request and rejects
genuine overlap rather than running concurrent model operations.

Do not expose the endpoint directly to the public internet. Authentication,
authorization, TLS termination, rate limiting, and multi-user isolation are
outside the current product boundary.

