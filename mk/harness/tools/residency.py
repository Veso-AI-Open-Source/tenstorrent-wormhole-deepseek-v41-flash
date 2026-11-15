#!/usr/bin/env python3
"""Page residency of files via mincore(2) (h01; DESIGN 3.2 residency gates). Works for page-cache files and for tmpfs /
shm files (a swapped-out tmpfs page counts as NOT resident). Stdlib only (runs on the host or inside any container).

    residency.py [--json] [--min FRAC] PATH...      (directories are walked)

Prints {"files", "bytes", "resident_bytes", "resident_frac", "min"}; exit 0 if resident_frac >= --min (default 0.99),
1 if below, 2 on error. Maps 1 GiB windows at a time, so a 269 GiB store needs no big vector."""
import ctypes, ctypes.util, json, os, sys

PAGE = os.sysconf("SC_PAGE_SIZE")
WINDOW = 1 << 30
libc = ctypes.CDLL(ctypes.util.find_library("c") or None, use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
PROT_READ, MAP_SHARED, MAP_FAILED = 1, 1, ctypes.c_void_p(-1).value


def resident_bytes(path):
    size = os.path.getsize(path)
    if size == 0:
        return 0, 0
    fd = os.open(path, os.O_RDONLY)
    res = 0
    try:
        for off in range(0, size, WINDOW):
            n = min(WINDOW, size - off)
            addr = libc.mmap(None, n, PROT_READ, MAP_SHARED, fd, off)
            if addr in (None, MAP_FAILED):
                raise OSError(ctypes.get_errno(), "mmap failed: " + path)
            try:
                pages = (n + PAGE - 1) // PAGE
                vec = ctypes.create_string_buffer(pages)
                if libc.mincore(addr, n, vec) != 0:
                    raise OSError(ctypes.get_errno(), "mincore failed: " + path)
                hit = sum(b & 1 for b in vec.raw)
                res += min(n, hit * PAGE)
            finally:
                libc.munmap(addr, n)
    finally:
        os.close(fd)
    return size, res


def main(argv):
    mn, paths, i = 0.99, [], 0
    while i < len(argv):
        a = argv[i]
        if a == "--json":
            pass
        elif a == "--min":
            mn = float(argv[i + 1]); i += 1
        else:
            paths.append(a)
        i += 1
    files = []
    for p in paths:
        if os.path.isdir(p):
            for d, _, fs in os.walk(p):
                files += [os.path.join(d, f) for f in fs if os.path.isfile(os.path.join(d, f))]
        elif os.path.isfile(p):
            files.append(p)
    tot = res = 0
    try:
        for f in files:
            s, r = resident_bytes(f)
            tot += s; res += r
    except OSError as e:
        print(json.dumps({"error": str(e)})); return 2
    frac = (res / tot) if tot else 0.0
    print(json.dumps({"files": len(files), "bytes": tot, "resident_bytes": res, "resident_frac": round(frac, 6), "min": mn}))
    return 0 if (tot and frac >= mn) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
