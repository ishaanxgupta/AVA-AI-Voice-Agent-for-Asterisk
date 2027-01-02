# Caller memory with Supermemory

**Off by default. No live verifier is connected yet.** Caller memory only works for a caller whose identity AVA has verified, so on this build it stays off on real calls. See [Caller verification](Caller-Verification.md).

With caller memory, an Agent knows a returning caller. It uses [Supermemory](https://supermemory.ai) to keep a short recap of each verified call and profile buckets built from those recaps.

## What happens on a call

1. **After verification,** AVA loads the caller's profile buckets and the recaps of their last two calls, once. The Agent uses them quietly. A first-time caller has none.
2. **During the call,** the Agent calls `search_memory` only when it needs a detail it does not already have. It first says a short line such as "Okay, let me gather more details on this." You choose the line, and a realtime voice model may put it in its own words.
3. **After the call ends,** AVA writes one recap and saves it. Supermemory updates the profile buckets from it for the next call.

Nothing is saved during the call, and the Agent has no tool to save.

Caller ID never unlocks memory. If you require a stronger check for `search_memory` in `caller_verification`, the buckets and the recap need it too.

When verification expires or the call is being transferred, searches stop and the Agent is not given the buckets again. On a transfer, AVA also takes them back out of an OpenAI Realtime conversation. The Agent may still remember what it has already read or said in that call.

What is said after a transfer starts is not in the recap unless the same caller verifies again. If two different people verify on one call, or one person verifies by PIN and then by an outside system, memory stops and no recap is saved. If Supermemory is slow or down, the call carries on without it.

## Set it up

1. Create an API key at [console.supermemory.ai](https://console.supermemory.ai). Put it in `.env` with a random key of your own:

   ```sh
   SUPERMEMORY_API_KEY=
   CALLER_MEMORY_KEY=      # openssl rand -hex 32
   ```

   Keep `CALLER_MEMORY_KEY` the same. AVA uses it to give each caller a private, unreadable ID. With a new key, AVA cannot find what was saved under the old one.

2. Add the settings to `config/ai-agent.local.yaml`:

   ```yaml
   caller_memory:
     enabled: true
     summary_provider: openai_llm
   providers:
     openai_llm:
       enabled: true
   ```

   `summary_provider` is the LLM that writes the recap. It must be enabled, even if your Agent uses a full voice provider such as OpenAI Realtime.

3. Add `search_memory` to the Agent's tools. Agents without it do not load or save anything.

Restart the engine after changing `.env`. Changes to `caller_memory` apply to new calls after a hot reload.

| Setting | Default | Meaning |
| --- | --- | --- |
| `enabled` | `false` | Turns caller memory on. |
| `summary_provider` | none, required | The enabled LLM that writes the recap, by the name it has in Providers. |
| `buckets` | `about_the_caller`, `caller_preferences`, `open_issues` | Up to 10 profile buckets, each a name and a sentence on what belongs in it. Do not reuse the name of a bucket your Supermemory organization already has. |
| `about` | a general line | One sentence about your business and its calls. It helps Supermemory pick out what matters. |
| `search_message` | "Okay, let me gather more details on this." | What the caller hears while the Agent searches. |

For example, a heating company might use:

```yaml
caller_memory:
  enabled: true
  summary_provider: openai_llm
  about: Calls between homeowners and a heating company that books repair visits.
  buckets:
    equipment: The boiler and heating the caller has, with model and age.
    visit_preferences: Visit times, how to get in, and how to contact them.
    open_issues: Faults, visits and promises that are not finished yet.
```

## What leaves AVA

- **To Supermemory:** the recap, the search queries and the caller's private ID. Phone numbers, customer IDs, and tenant and Agent names are not used to label a caller. The recap is written from what was said, so it can still name people and places.
- **To the recap's LLM:** the transcript of the verified caller's call.

The recap's instructions leave out phone, card and account numbers, passwords and PINs. AVA then removes long numbers and values that follow words such as "PIN". This is a safety net, not a full redactor. A caller who asks not to be remembered gets no recap. Tell callers that you keep notes where the law requires it.

Call history records that a search ran, without the query or the notes.

## Delete a caller's memory

AVA has no control for this yet. Open [console.supermemory.ai](https://console.supermemory.ai) and delete the caller's namespace.

## Troubleshooting

| Log line | Meaning |
| --- | --- |
| `no caller verifier is connected` | Expected on this build. |
| `set SUPERMEMORY_API_KEY and a CALLER_MEMORY_KEY` | A key is missing, or `CALLER_MEMORY_KEY` has fewer than 32 characters. |
| `No call recap saved: openai_llm could not write it` | That LLM is not enabled, has no key or timed out. |
| `No call recap saved: nothing to keep` | The call held nothing worth keeping, or the caller asked not to be remembered. |
| `No call recap saved: this caller may not use memory` | Your rules for `search_memory` need a stronger check, or two people verified. |
| `Saving the call recap failed: key_rejected` | Supermemory refused the API key. |
| `Setting the profile buckets failed: name_taken` | A bucket name is already an organization-wide bucket in Supermemory. Rename it here. The recap was still saved. |
