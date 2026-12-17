# Local preview services

`LocalRAGService` in `local_api.py` combines the domain mixins. Shared constants
and helpers live in `_shared.py`. The service modules can be imported without
starting the API or constructing a library.

Read overridable values from their owning modules at call time.
Override `_shared.X` (provider clients and `ROOT_DIR`) or `cli_llm.CLI_LLM`, never `local_api.X`.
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
