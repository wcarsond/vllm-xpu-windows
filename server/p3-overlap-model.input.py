# p3-overlap-model.input.py - #3 reframe: serial (transfer THEN decode = sum) vs OVERLAP (decode WHILE next chunk
# transfers = max). Serial needs T>2*link/(1-r); overlap only needs T>link. Uses the MEASURED decode T=16.5 GB/s.
#   run:  ..\.venv312\Scripts\python.exe p3-overlap-model.input.py
# NOTE: this is a MODEL (the serial->overlap change), not a measurement. Realizing the overlap = a double-buffered
# transfer+decode pipeline (decode chunk k while chunk k+1 arrives). That's the tractable form of #3.
T = 16.5
print("=== #3: serial vs overlapped transfer+decode | measured decode T = %.1f GB/s ===" % T)
print("  link  r      serial 1/(r+link/T)   OVERLAP 1/max(r,link/T)")
for link in (8.0, 13.7):
    for r in (0.70, 0.58, 0.31):
        serial = 1.0 / (r + link / T)
        overlap = 1.0 / max(r, link / T)
        print("  %4.1f  %.2f   %5.2fx %-8s         %5.2fx %-8s" %
              (link, r, serial, "(loses)" if serial < 1 else "(WINS)",
               overlap, "(loses)" if overlap < 1 else "(WINS)"))
print("\nserial needs T>53/91; OVERLAP needs only T>link (8/13.7) - which 16.5 ALREADY clears.")
print("binding condition changed from 'decode fast enough to add' to 'decode faster than the link'. we clear it.")
