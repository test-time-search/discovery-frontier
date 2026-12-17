def run_cleanup_step(label, fn, cleanup_errors):
    try:
        fn()
    except Exception as exc:
        cleanup_errors.append((label, exc))
