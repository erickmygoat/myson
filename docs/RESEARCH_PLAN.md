# From the precursor research to myson: what to build

The old `my_son` tree carried a lot of research (Darwin-Gödel and Huxley-Gödel machines,
DreamNet, Titans, Nested Learning, multi-agent debate, a safety verifier). Read as code, almost
all of it was untrained neural modules or placeholders: random outcomes, keyword scores, a
hard-coded "67 % savings". The *ideas* are still good. This plan keeps the ideas and rebuilds
each one in text space around the model myson already runs (Gemma 4 26B-A4B), where it can be
measured on this laptop. Nothing here trains weights.

Rule for every item: it ships only if a measurement moves, and anything that changes how myson
behaves stays behind the human review gate.

## 0. Prerequisite: the evaluation harness (roadmap 3.2)

Every item below needs a held-out question set with ground truth and timing. Build it first:
math (exact answers), code (run the tests), multi-step reasoning, and recall across sessions.
Arms: plain chat, thinking mode, recursion, then each new item. Report accuracy, model calls and
seconds per question. Without this, none of the rest can be judged.

## 1. A self-edit archive with lineage (Darwin-Gödel Machine, Huxley-Gödel Machine)

- **Source:** `dgm_archive.py` (real bookkeeping: versions, parent links, fitness, rollback) and
  `clade_evolution.py` (the HGM idea: judge a variant by how well its *descendants* do,
  "clade metaproductivity", and pick parents by Thompson sampling over those results; the old
  code drew its outcomes at random).
- **Build:** `myson/learning/archive.py`. Every applied persona/prompt/config variant becomes a
  node with its parent. Fitness is the harness score from step 0, never a made-up number. A new
  proposal is generated from a parent picked by Thompson sampling over Beta(successes+1,
  failures+1) of that parent's clade, and evaluated against its parent on the same questions.
- **Gate:** a child is *proposed* only when it beats its parent; it still waits in SEAL's review
  queue for the owner. Rollback to any node.
- **Cost:** one harness run per candidate (tens of model calls). Run overnight, not in chat.

## 2. Sleep: scheduled consolidation (DreamNet, Nested Learning)

- **Source:** DreamNet's importance-scored replay and threshold consolidation; Nested Learning's
  memory levels refreshed at different rates (both dead or untrained in the old code).
- **Build:** a `myson sleep` job over the existing memory tiers. The model scores recent episodic
  records for importance; the top ones are summarised into a session note; notes above a
  threshold are promoted to the long-term tier; near-duplicates are merged. Three refresh rates:
  per turn (working), per session (summary), per sleep (long-term).
- **Gate:** additive only, with the existing forgetting guard; summaries keep a link to their
  source records.
- **Measure:** cross-session recall questions in the harness, before and after a sleep.

## 3. Surprise-gated long-term memory (Titans)

- **Source:** `titans_memory.py`: write to memory only what was surprising.
- **Build:** every turn still goes to the episodic log, but a turn is offered to the long-term
  tier only when it is new (low similarity to what is stored) or contradicts a stored note.
  Contradictions are flagged rather than overwritten.
- **Measure:** recall precision on the harness with a growing store; store size over time.

## 4. Debate as a verifier arm (multi-agent debate)

- **Source:** `agent_debate.py` (roles, critique rounds, synthesis; the old confidences were
  random and consensus ignored the answers).
- **Build:** one model, several role prompts (solver, critic, devil's advocate, synthesiser), two
  rounds, consensus by agreement of normalised answers (as self-consistency already does).
- **Measure:** an A/B arm against plain self-consistency at equal model-call budgets. Keep only
  if it wins on the hard math and reasoning sets.

## 5. An output check that does not over-refuse (safety verifier)

- **Source:** `safety_verifier.py` (pattern rules and conversation-level invariants; the neural
  part was untrained).
- **Build:** a small post-generation check for the few hard rules myson has, plus
  conversation invariants (for example, never reveal a stored secret the user marked private).
- **Gate:** measured on the false-refusal set (roadmap 3.5) first, so it cannot become a source
  of refusals on ordinary questions.

## Order

Step 0, then roadmap 3.3 (isolation) and 3.4 (thinking mode on the router), then items 2 and 3
(memory, cheap and testable), then 4 (an A/B arm), then 1 (the most expensive), with 5 alongside
3.5. Fine-tuning (3.6) comes after, using what these measurements show.
