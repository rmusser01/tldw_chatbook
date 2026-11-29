---
id: TASK-41051
title: "Services built in the app's wiring take narrow callables instead of the whole app"
status: Done
assignee:
- '@claude'
created_date: 2026-11-15 02:03
updated_date: 2026-11-29 18:24
labels:
- follow-up
- architecture-review-2026-10-25
- architecture
priority: low
references:
- tldw_chatbook/app_service_wiring.py
- tldw_chatbook/app_feature_glue.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ADR-250 rule 5 says consumers get the members they use, not the app. On dev ecad404bd4 (2026-11-15), the app still hands itself to two groups of services:
- **Study, Quiz and Research services**, through `notification_app=self` (`app_service_wiring.py:2409`, `:2418` and `:2468`).
- **Five `lambda: self` getters:**
  - `DailyReportDemoService` (`:2526`);
  - the automation handler (`:2687` and `app_feature_glue.py:101`);
  - `BriefingJobHandler` (`:2729`);
  - `ReminderHandler` (`:2747`).

Found by TASK-36947.4's review. These sites were outside that task's scope; PR #3476 converted only the toast targets that the Console controller reaches. A service that holds the app can reach all of it, which is what the services bundle exists to stop.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each listed service takes only the members or callables it uses; toasts go through a notify-only target
- [x] #2 None of them holds or returns the app
- [x] #3 Their tests pass
<!-- AC:END -->

## Implementation Plan

What each listed service reads from the app at base f25b733e25, with its callees (AST and getattr strings). `NotificationDispatchService.dispatch(app=...)` hands the app to `show_notification`, which reads `show_toast` (nothing in the app defines it) and `notify`; its fallback reads `notify` again.

| Service (site) | Reads |
| --- | --- |
| `LocalStudyService`, `LocalQuizService`, `LocalResearchService` (`app_service_wiring.py:2395`, `:2404`, `:2454`) | `notify`, through dispatch |
| `DailyReportDemoService` (`:2512`) | `notify`, through dispatch |
| `BriefingJobHandler` (`:2715`), `ReminderHandler` (`:2733`) | `notify`, through dispatch |
| `AutomationDefinitionHandler` (`app_feature_glue.py:101`) | `notify`, through dispatch; `library_rag_search_service`, through its executor (`execute_recurring_question`, `run_library_rag_search`) |
| `SchedulingService` (`:2673`, the description's "automation handler" site) | `active_server_id`; through `compute_local_health`: `library_rag_search_service`, `media_reading_scope_service`, `notes_scope_service`, `chachanotes_db` |

1. `dispatch` gains `notify=`, a bound toast callable. It is delivered through the existing path, so `markup=False`, the settings checks and the retry stay the same. `app=` stays for callers outside this task (media, watchlists, evaluations, Dreams).
2. The six toast-only services take `notify` instead of the app or its getter; the app passes its bound `notify`. No thread change: they call the same method on the same thread as today.
3. `AutomationDefinitionHandler` takes `notify` and `rag_search_service_getter`, read per run; its executors receive the search service instead of the app.
4. `SchedulingService` takes `active_server_id_getter` and `local_health`, one callable from a definition row to `(health, reason)`. The app's own method computes it, so the service reads none of the four members. Without it (headless), health stays `capability_unavailable`, as it was with no app.
5. AC#2 guard in the laned `Tests/Architecture/test_application_services_bundle.py`: an AST check that no listed constructor call hands over `self`, or a lambda or wrapper around it, plus a check on a built app that none of the eight objects holds the app and no `*_getter` returns it. Both red first.
6. Update the tests that build these services; live check of Study, Research, Schedules and Home.

## Implementation Notes

- `NotificationDispatchService.dispatch` takes `notify=`, the app's bound toast callable. It is wrapped as `SimpleNamespace(notify=...)` and goes down the existing delivery path, so `markup=False`, the settings checks and the fallback are unchanged. `app=` stays for media, watchlists, evaluations and Dreams, which this task does not list.
- `LocalStudyService`, `LocalQuizService`, `LocalResearchService`, `DailyReportDemoService`, `BriefingJobHandler` and `ReminderHandler` take `notify` in place of `notification_app`, `app_getter` or `notification_app_getter`. The app passes `self.notify`: the same method, on the same thread as before (no `call_from_thread` was involved, and none was added).
- `AutomationDefinitionHandler` takes `notify` and `rag_search_service_getter`, read per run as before. Its executors now receive the search service instead of the app; `execute_recurring_question` wraps it for `run_library_rag_search`, whose other callers still pass the app.
- `SchedulingService` takes `active_server_id_getter` and `local_health`. The app's `_local_automation_health` computes the health, so the service reads none of the four members `compute_local_health` needs. With neither wired (headless), health is `capability_unavailable` as it was without an app.
- AC#2 guards, in the laned `Tests/Architecture/test_application_services_bundle.py`:
  - `test_the_wiring_hands_the_app_to_none_of_its_narrowly_built_services` refuses `self` used as a value (`self`, `lambda: self`, `partial(f, self)`, `self.app`) in any listed constructor call in `app*.py`;
  - `test_no_narrowly_built_service_holds_or_returns_the_app` builds the real app and checks every attribute and every `*_getter` of the eight objects. It also pins all seven toast attributes to `app.notify`, `local_health` to the app's own method and the search getter to the app's service, and it counts a `functools.partial` that carries the app as holding it.
  - Red before the change: both failed and named all eight sites. Green after.
- `run_library_rag_search` over the passed service: `test_retrieval_runs_on_the_search_service_it_is_given` (new). At base it fails (no query reached the service), because the service was read off an app-shaped object.
- Review r1: the built-app guard pinned one toast of seven and did not see a partial. It is red now for `notify=` removed from each of Quiz, Research, Daily Report, Briefing, Reminder and Automation, for a bound method that returns the app as the reminder's `notify`, for `local_health` set to a partial that carries the app (positional or keyword), and for any other `local_health` callable. Study, Quiz and Daily Report each got a delivered-toast test through the real dispatch service, each red with `notify=` removed from that service's dispatch call. A stale `app_getter` comment in `scheduler/loop.py` and a leading blank line in the quiz tests are fixed.
- `app_lookup_census.tsv`: `Scheduling` 5 to 4. `app_feature_glue.py` and `app_service_wiring.py` keep their line counts.
- AC#3. Plain runs of `Tests/{Scheduling,Study_Interop,Research,Research_Interop,Notifications,Subscriptions}` gave 336 failed, 2366 passed here and 335 failed, 2365 passed at base f25b733e25. The only difference is `test_reload_request_during_tick_is_not_erased_before_sleep`, which passes alone. Almost all of the rest are the local `RecoveryRequired: raw_source_selection_changed`. With the bootstrap-profile marker, the failing nodes of the files changed here pass, except `test_the_real_app_wiring_getter_reads_chachanotes_db_live_not_frozen_at_boot`, which fails the same way at base. The Schedules UI files, run with that marker, have load-dependent failures on both builds: 34 nodes failed once here, 29 of them in two base runs, and the other five passed on a rerun or also failed at base (`test_automations_tab_transfer_keybindings_are_retired`: the queue table was still empty when it asserted, on both builds).
- Live check on a scratch profile: Home, Schedules, Research and Study opened. A reminder titled `fi [b]toast[/b]` fired and its toast showed the text literally, and creating a Study deck showed its toast. Exit status 0.
- Files: `Notifications/notification_dispatch_service.py`, `Study_Interop/local_study_service.py`, `Study_Interop/local_quiz_service.py`, `Research_Interop/local_research_service.py`, `Subscriptions/daily_report_demo.py`, `Scheduling/automation_execution.py`, `Scheduling/scheduler/handlers/{automation,briefing,reminder}_handler.py`, `Scheduling/services/scheduling_service.py`, `Scheduling/scheduler/loop.py` (comment), `app_service_wiring.py`, `app_feature_glue.py`, and the tests that build these services.
