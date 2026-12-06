# Speaker profile starter

Start with `examples/profile_demo.cpp`. It simulates three one-minute sessions
with nine fillers each, followed by a session with six. No model is needed.

From the repository root, using a desktop C++ compiler:

```powershell
New-Item -ItemType Directory -Force firmware/.build | Out-Null
g++ -std=c++11 -Wall -Wextra -pedantic -Ifirmware/include firmware/examples/profile_demo.cpp firmware/src/SessionMetrics.cpp firmware/src/SpeakerProfile.cpp firmware/src/FeedbackPolicy.cpp -o firmware/.build/profile_demo.exe
./firmware/.build/profile_demo.exe
```

Expected output:

```text
Calibration session 1 recorded
Calibration session 2 recorded
Calibration session 3 recorded
Today: 6.0/min; baseline: 9.0/min; difference: -3.0/min
```

## Read the code in this order

1. `include/SpeechObservation.h`: the input contract. Each observation is one
   final filler event with session-relative timestamps and a confidence score.
2. `src/SessionMetrics.cpp`: turns events into a count and a rate. The denominator
   is total practice time including pauses, not voice activity time.
3. `src/SpeakerProfile.cpp`: pools the first three qualifying sessions into a
   baseline, then updates a separate recent average. These calibration settings
   and the 0.8 confidence threshold are prototype choices to validate.
4. `src/FeedbackPolicy.cpp`: compares a session against the saved baseline.
5. `include/ProfileStore.h`: a future persistence interface. There is no flash
   implementation yet; all current profile data lives in RAM.

## Connecting a future model

Begin a session only when the user starts practice. Select their profile manually.
Pass `false` to `begin` if filler detection is unavailable: absence of a model
must not be reported as perfect performance. Keep the detector running throughout
the session and mark the session invalid if inference or capture loses coverage.

The model adapter must combine overlapping window predictions into final events
and emit them in chronological order. `add` rejects overlaps as a defensive check;
it does not perform general event segmentation. All filler types currently share
one counter. The adapter should emit only accepted filler labels.

On DMA overflow, call `markAudioGap()` alongside the existing feature extractor
reset. This first version invalidates the whole session rather than guessing how
much speech was lost. At the end, use this order:

```cpp
SessionSummary summary = session.finish(elapsedMs);
Feedback feedback = policy.evaluate(profile, summary);
bool updated = profile.update(summary);
// Display feedback. Once storage exists, save only if updated is true.
```

Sessions under 30 seconds do not update the profile. Calibration pools event counts
and durations; after calibration each qualifying session has 10% influence on the
recent mean. Feedback reports a numerical difference, not a statistical claim.
Use comparable practice tasks when comparing sessions.

The microphone loop now polls Serial Monitor commands and marks active sessions
invalid on capture errors. The desktop example is outside `src/` so it is
not compiled into the ESP32 application. Next milestones are real event adapters,
NVS persistence, and separate validated metrics for
pace and repetitions. Pace, goals, variability, and automatic speaker recognition
are not implemented in this starter.

## Start and stop practice on the ESP32 (Mac)

Upload from the Mac, then open Serial Monitor at 115200 baud. Send lowercase
`start` or `stop` followed by Enter (LF, CR, and CRLF are supported). There is
one current speaker, ID 1. These commands do not save anything to flash.

`main.cpp` contains three pieces:

- Session state holds the profile, metrics, active flag, and start time.
- `pollSerialCommands()` buffers incoming characters without waiting for a line.
  It processes at most 32 characters per audio iteration and rejects long lines.
- `handleCommand()` starts the timer or finishes the session, evaluates feedback,
  and attempts a profile update. A repeated start does not reset the timer, and
  a repeated stop does not record another session.

The filler detector is explicitly unavailable (`practiceSession.begin(false)`).
Until a real detector is integrated, stop must print feedback unavailable and
profile unchanged, even if you speak for more than 30 seconds. Do not change this
flag to true without connecting a detector that covers the session.

Hardware checklist (run on the Mac):

1. Send `stop` before `start`: expect "No active practice session."
2. Send `start`, wait several seconds, then `start` again: expect "already active".
3. Send `stop`: duration should include the time since the FIRST start; feedback
   should be unavailable and the profile unchanged.
4. Send `stop` again: expect no active session.
5. Send an unknown command: expect the command list. Send a line longer than
   31 characters: expect a length error; the next normal command should work.
6. Check that audio and feature statistics continue while using the commands.

Command reading adds no wait for serial input; microphone reads still use the
existing audio buffering behavior. Stats output may appear between responses.

## Run the logic checks

```powershell
g++ -std=c++11 -Wall -Wextra -pedantic -Ifirmware/include firmware/test/profile_tests.cpp firmware/src/SessionMetrics.cpp firmware/src/SpeakerProfile.cpp firmware/src/FeedbackPolicy.cpp -o firmware/.build/profile_tests.exe
./firmware/.build/profile_tests.exe
```

The checks cover event filtering, duplicate rejection, missing detectors, audio
gaps, short sessions, duration-weighted calibration, and a frozen baseline.
