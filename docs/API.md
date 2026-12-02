# API contract

The server exposes only:

- `GET /v1/models`
- `POST /v1/chat/completions`

Chat Completions supports non-streaming JSON and close-delimited HTTP/1.1 SSE.
SSE emits JSON `data:` frames, then `data: [DONE]`, and closes the connection.

Messages preserve `system`, `user`, `assistant`, and `tool` roles. Client
tool definitions are transported to the model. The server returns
model-generated tool calls and accepts tool-result messages, but never executes
client tools.

Final text appears in standard `message.content` or `delta.content`. Reasoning
appears in the documented extension `message.reasoning_content` or
`delta.reasoning_content`. Control-phase bytes are never exposed.

Usage follows the q36 counters:

```text
prompt_tokens = input_tokens + injected_transition_tokens
completion_tokens = generated_tokens
total_tokens = prompt_tokens + completion_tokens
generated_tokens = reasoning_tokens + final_answer_tokens + control_tokens
```

Supported controls include `max_tokens`/`max_completion_tokens`,
`temperature`, `top_p`, `top_k`, `seed`, `stop`, `thinking`,
`reasoning_effort: "none"`, `reasoning_budget`,
`reasoning_budget_message`, and `q36_stop_tokens`. Unsupported fields are
rejected.

API images are accepted only as `data:image/png;base64,...` or
`data:image/jpeg;base64,...`. Remote image URLs are rejected.

The server is stateless and serial. Clients submit the complete transcript for
each HTTP request. A genuinely overlapping inference request receives HTTP 429.

