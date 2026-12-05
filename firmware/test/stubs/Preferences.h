#pragma once

#include <cstdint>
#include <map>
#include <string>

class Preferences {
public:
    static void failWrites(bool fail) { failWrites_ = fail; }
    bool begin(const char* name, bool) { namespace_ = name ? name : ""; return true; }
    void end() {}
    bool isKey(const char* key) const { return values_.count(namespace_ + ":" + key) != 0; }
    float getFloat(const char* key, float fallback) const {
        auto it = values_.find(namespace_ + ":" + key);
        return it == values_.end() ? fallback : static_cast<float>(it->second);
    }
    uint32_t getULong(const char* key, uint32_t fallback) const {
        auto it = values_.find(namespace_ + ":" + key);
        return it == values_.end() ? fallback : static_cast<uint32_t>(it->second);
    }
    size_t putFloat(const char* key, float value) {
        if (failWrites_) return 0;
        values_[namespace_ + ":" + key] = value; return sizeof(float);
    }
    size_t putULong(const char* key, uint32_t value) {
        if (failWrites_) return 0;
        values_[namespace_ + ":" + key] = value; return sizeof(uint32_t);
    }
private:
    std::string namespace_;
    static inline std::map<std::string, double> values_;
    static inline bool failWrites_ = false;
};