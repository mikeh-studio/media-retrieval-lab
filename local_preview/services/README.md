# Local preview services

`LocalRAGService` in `local_api.py` combines the domain mixins. Shared constants
and helpers live in `_shared.py`. The service modules can be imported without
starting the API or constructing a library.

Seams are values that tests or the runtime override and that two or more modules use.
Read them from their owner at call time and override them there, never as `local_api.X`:
`_shared.X` (provider clients, `ROOT_DIR`, the `FEEDBACK_*` tunables), `cli_llm.CLI_LLM`,
and `grounded_answer.assess_*`. Helpers used by a single module are imported normally and
patched in the module that uses them (for example `search.select_evidence`).
Services never name the assembled `LocalRAGService` class.
Mixins hold no state and define no `__init__`. List the host members each mixin
uses in its `REQUIRES_HOST` tuple, and any member it reads with `getattr(self, name, default)`
in `OPTIONAL_HOST`.

| Domain | Module |
| --- | --- |
| study | `study.py` (`StudyServiceMixin`) |
| summaries | `summaries.py` (`SummaryServiceMixin`) |
| ingest | still in local_api.py |
| search | `search.py` (`SearchServiceMixin`) |
| feedback | `feedback.py` (`FeedbackServiceMixin`) |
| ask | `ask.py` (`AskServiceMixin`) |
| labels_eval | still in local_api.py |
| subscriptions | still in local_api.py |
| ocr | still in local_api.py |
| catalog | still in local_api.py |
