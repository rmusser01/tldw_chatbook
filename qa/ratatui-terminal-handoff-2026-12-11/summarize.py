"""Print one run's results.json compactly: python summarize.py <results.json>."""
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
if "failed" in d: print("FAILED:", d["failed"][:3000])
h = d.get("hidden_hold", {}); ho = d.get("handoff", {}); k = d.get("key_routing", {}); e = d.get("exit", {})
print(d["label"], "| shell", d.get("shell"), "| modes", d.get("console_modes"), "| guard", d["guard"], "| quit", d["quit_mode"], "| boot_to_shell_ms", d.get("boot_to_shell_ms"))
print(" hello:", d.get("hello"))
print(" hold:", {x: h.get(x) for x in ("seconds","child_ticks_during_hold","expected_ticks","child_max_tick_gap_ms","writer_queue","suspended_writes","dropped_writes","event_loop_stalled","legacy_text_chunks_while_hidden","rss_mb_start","rss_mb_end","after_refresh_callbacks_run_while_hidden")})
print(" keys while shell owns:", d.get("keys_while_shell_owns"))
print(" resize hidden:", d.get("resize_while_hidden")); print(" resize visible:", d.get("resize_while_visible"))
for name in ("shell_to_legacy_internal","shell_to_legacy_observed","legacy_resume_part","legacy_to_shell_internal","legacy_to_shell_observed","legacy_suspend_part","channel_and_shell_take_part"):
    print(f"  {name}: {ho.get(name)}")
print(" leaks: legacy-while-shell", ho.get("legacy_text_chunks_while_shell_owns"), "shell-while-legacy", ho.get("shell_text_chunks_while_legacy_owns"), "| modes on return", ho.get("modes_shell_found_on_return"), "equal released:", ho.get("modes_found_equal_released"))
print(" mouse while shell owns:", d.get("mouse_while_shell_owns")); print(" mouse while legacy owns:", d.get("mouse_while_legacy_owns"))
print(" key routing:", k)
print(" child final:", d.get("child_final"))
print(" exit:", e)
