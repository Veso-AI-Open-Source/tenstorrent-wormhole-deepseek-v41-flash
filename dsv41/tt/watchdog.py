"""Heartbeat for long device runs: a daemon thread that prints where the model is every `every` seconds.
Two full-model runs have spun forever with no output; this says WHERE, since the main thread is inside a
C++ call and cannot be asked."""
import sys, threading, time, faulthandler


def start(model, every=45, dump_after=240):
    t0 = time.time(); last = {"w": None, "since": time.time()}
    def beat():
        while True:
            time.sleep(every)
            w = getattr(model, "where", "?")
            if w != last["w"]: last["w"], last["since"] = w, time.time()
            stuck = time.time() - last["since"]
            print(f"[watchdog] t+{time.time()-t0:.0f}s at: {w} (unchanged {stuck:.0f}s)", flush=True)
            if stuck > dump_after:
                print("[watchdog] STUCK - python stacks:", flush=True); faulthandler.dump_traceback(file=sys.stdout, all_threads=True); sys.stdout.flush()
                last["since"] = time.time()
    threading.Thread(target=beat, daemon=True).start()
    # A hard hang inside a C++ call holds the GIL, so the Python heartbeat above goes silent. faulthandler's own
    # C-level timer thread still dumps every Python frame, which at least names the op that never returned.
    faulthandler.dump_traceback_later(max(dump_after, 90), repeat=True, file=sys.stdout)
