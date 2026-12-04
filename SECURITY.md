# Security policy

## Reporting

Open the repository's **Security and quality** tab and select **Report a
vulnerability** to send the maintainers a private report. If the button is
unavailable, open an issue asking for a private contact and share technical
details only through that private channel.
[GitHub's private reporting instructions](https://docs.github.com/en/code-security/how-tos/report-and-fix-vulnerabilities/report-privately)

pca3-q36-353 is provided as-is for education.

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

