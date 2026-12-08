# Firmware and dashboard

## Start the dashboard

The ESP32-S3 hosts the complete web application. It starts automatically on boot
after the model initializes. There is no npm server, cloud deployment, or required
Python process. `ml/scripts/live_dashboard.py` is a separate USB/serial dashboard.

From the repository root, with PlatformIO installed:

```powershell
pio run -d firmware
pio run -d firmware -t upload
pio device monitor -d firmware -b 115200
```

If multiple serial ports are present, specify `--upload-port COMx` for upload and
`--port COMx` for the monitor. Close other serial monitors before uploading.

1. Power the XIAO ESP32-S3 with the speaking-coach firmware installed.
2. Join Wi-Fi **ESP32-SpeakingCoach**, password **coach1234**, from a phone or laptop.
3. Stay connected even if the OS says the network has no Internet.
4. Open **http://192.168.4.1/**. The serial boot log also prints the actual address.
5. Stay quiet during the initial microphone noise calibration, then speak.

Once flashed, USB is only needed for power or optional serial diagnostics. The
hotspot does not need an existing router. This is a normal HTTP page, not a captive
portal; open the address explicitly. UI source changes require rebuilding and
flashing the firmware, then reloading the page.

| Button / serial command | Action |
| --- | --- |
| User 1/2/3 / `1`, `2`, `3` | Select an existing profile; load voice weights and pace baseline |
| Adapt Voice / `c` | Capture silence, speech, uh, um examples and train the residual classifier |
| Pace Baseline / `p` | Learn the selected user's speaking pace over 60 seconds |
| Reset Voice / `r` | Delete the selected user's voice weights; preserves the pace baseline |
| Reset Stats / `x` | Clear rolling speaking statistics |
| Serial `s` | Print the last coaching report |
| Serial `m` | Print internal free/minimum/largest heap block, tensor arena usage, and inference stack minimum free space |

Core 1 reads 320 samples (20 ms at 16 kHz), updates acoustic metrics and MFCCs.
After a full 50-frame window is available, every 12 chunks (~240 ms) it copies
the features and notifies Core 0 if inference is idle. Core 0 runs inference,
adaptation, coaching, and HTTP/serial service. The task wakes at least every 15 ms
when idle; this is not a guarantee of HTTP latency while inference or SGD runs.
The browser waits 300 ms after each status request finishes before starting
another, so slow responses do not accumulate overlapping polls.
