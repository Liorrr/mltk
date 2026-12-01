But agents regularly make schema-invalid calls,
over-fetch resources, and retry endlessly. These are
testable bugs. mltk makes them pytest assertions.

**No other testing tool validates agent tool calls
against the server's declared JSON Schema. No other
tool asserts on MCP resource access patterns. mltk is
the first.**

