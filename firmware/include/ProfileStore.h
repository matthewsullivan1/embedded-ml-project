#pragma once
#include "SpeakerProfile.h"

// Storage contract only. An ESP32 Preferences implementation can be added after
// the profile format settles. Profiles currently live in RAM and reset on reboot.
class ProfileStore {
public:
    virtual ~ProfileStore() = default;
    // Return false for a missing/unreadable profile; leave output unchanged.
    virtual bool load(uint32_t speakerId, SpeakerProfile& output) = 0;
    virtual bool save(const SpeakerProfile& profile) = 0;
};
