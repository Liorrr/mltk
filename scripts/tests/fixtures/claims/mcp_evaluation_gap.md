### The testing gap

None of this adoption came with testing tools. An agent
discovers tools via `tools/list`, calls them via
`tools/call`, reads resources via `resources/read` --
and nobody validates that the agent's arguments match
the server's schema, or that the agent accessed only
the resources it should have, or that it handled errors
without getting stuck in a retry loop.
