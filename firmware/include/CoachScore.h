#pragma once
#include <stdint.h>

// Session score and posture-light decision, computed on the speech board.
// Speech comes from this board's own labels/fluency; posture (good/bad/unknown)
// comes from the laptop's camera skeleton and expires if not refreshed.
class CoachScore {
public:
    enum class Posture : uint8_t { Unknown = 0, Good = 1, Bad = 2 };
    static constexpr uint32_t kMinScoreMs = 3000;    // no score until this much speaking is measured
    static constexpr uint32_t kMaxStepMs = 500;      // a stalled loop can't add more than this
    static constexpr uint32_t kSpeechHoldMs = 1500;  // short pauses still count as speaking
    static constexpr uint32_t kPostureLeaseMs = 1500;
    static constexpr uint32_t kAlertOnsetMs = 1000;  // bad posture must hold this long before blinking

    void setPosture(Posture p, uint32_t now) {
        if (p == Posture::Bad && !(posture_ == Posture::Bad && fresh(now))) badSince_ = now;
        posture_ = p;
        postureAt_ = now;
    }

    // Call often. `active` = coaching session running; `voice` = latest label isn't silence.
    void tick(uint32_t now, bool active, bool voice, float fluency) {
        if (voice) { lastVoice_ = now; heardVoice_ = true; }
        if (active && !wasActive_ && ended_) reset();
        if (active && wasActive_ && speaking(now)) {
            uint32_t dt = now - last_;
            if (dt > kMaxStepMs) dt = kMaxStepMs;
            speechMs_ += dt;
            fluencySum_ += fluency * dt;
            const Posture p = current(now);
            if (p != Posture::Unknown) {
                bodyMs_ += dt;
                if (p == Posture::Good) goodMs_ += dt;
            }
        }
        wasActive_ = active;
        last_ = now;
    }

    void end() { ended_ = true; }  // Freeze as final; the next session start resets.
    void clear() { *this = CoachScore{}; }  // Profile switch: never carry another speaker's score.

    bool postureAlert(uint32_t now, bool cuesAllowed) const {
        return cuesAllowed && speaking(now) && current(now) == Posture::Bad
               && uint32_t(now - badSince_) >= kAlertOnsetMs;
    }

    int speech() const { return speechMs_ >= kMinScoreMs ? round(fluencySum_ / speechMs_) : -1; }
    int body() const { return bodyMs_ >= kMinScoreMs ? round(100.0f * goodMs_ / bodyMs_) : -1; }
    int combined() const {
        if (speech() < 0 || body() < 0) return -1;
        return round(0.5f * fluencySum_ / speechMs_ + 0.5f * 100.0f * goodMs_ / bodyMs_);
    }
    bool final() const { return ended_; }

private:
    static int round(float x) { return static_cast<int>(x + 0.5f); }
    bool fresh(uint32_t now) const { return uint32_t(now - postureAt_) <= kPostureLeaseMs; }
    Posture current(uint32_t now) const { return fresh(now) ? posture_ : Posture::Unknown; }
    bool speaking(uint32_t now) const { return heardVoice_ && uint32_t(now - lastVoice_) <= kSpeechHoldMs; }
    void reset() {
        speechMs_ = bodyMs_ = goodMs_ = 0;
        fluencySum_ = 0.0f;
        ended_ = false;
    }

    Posture posture_ = Posture::Unknown;
    uint32_t postureAt_ = 0, badSince_ = 0, lastVoice_ = 0, last_ = 0;
    uint32_t speechMs_ = 0, bodyMs_ = 0, goodMs_ = 0;
    float fluencySum_ = 0.0f;
    bool heardVoice_ = false, wasActive_ = false, ended_ = false;
};
