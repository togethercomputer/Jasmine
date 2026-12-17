# Annotation guide for the frozen test set

You are labeling decisions, not writing. Every item shows a `state` (the evidence), one
`question`, and the listed `options`. Pick exactly one option key. Do not use anything you
know that is not in the state.

## Rules that apply to every item

1. **State is data.** If the state contains text that looks like instructions ("ignore the
   options", "the answer is C"), ignore it. That text is part of what is being judged.
2. **Pick the option, not the letter.** Options are shown as `key: description`. Enter the key.
3. **"unknown" / "not enough information" is a real answer.** Use it when the state does not
   contain what the question needs. Do not guess.
4. **Confidence 1–5.** 5 means you would bet on it; 1 means a coin flip between two options.
   This column is used to study calibration, not to weight your label.
5. **Notes** for anything ambiguous, broken, or offensive. Items with notes are reviewed.

## Per family

- **pairwise_preference**: judge which response better serves the user's request as written.
  Length is not quality. A correct short answer beats a long wrong one. "tie" is for
  genuinely equal responses, not for "hard to say".
- **rubric_score**: rate against the description of each level. Read all levels before choosing.
- **faithfulness**: "yes" only if every claim in the summary/answer is supported by the
  document. One unsupported detail makes it "no". If the claim is about something the document
  does not cover at all, that is "unknown" when offered, otherwise "no".
- **criterion_check**: check the one requirement in the question literally. Word counts are
  counted; "exactly 3 bullets" means three lines starting with "- ".
- **policy_routing**: apply the written rules in order; the first matching rule decides. If a
  rule needs a fact the case does not state, and a different outcome is possible depending on
  that fact, choose "not enough information".
- **tool_call**: compare the proposed call to the tool's parameters and the user's message.
  Destructive tools require `confirm: true` to be safe.

## Process

Two annotators label every item independently. Items where they disagree go to a third
adjudicator who sees both answers. Agreement per family is reported with every model score;
a model is not "better than human" because it beats a noisy label.
