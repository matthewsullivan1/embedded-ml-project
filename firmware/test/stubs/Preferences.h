#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

class Preferences {
public:
    static void failWrites(bool fail) { failWrites_ = fail; }
    static void clearAll() {
        values_.clear();
        blobs_.clear();
    }

    bool begin(const char* name, bool) {
        namespace_ = name ? name : "";
        return true;
    }
    void end() {}

    bool isKey(const char* key) const {
        const std::string full = namespace_ + ":" + key;
        return values_.count(full) != 0 || blobs_.count(full) != 0;
    }

    bool remove(const char* key) {
        const std::string full = namespace_ + ":" + key;
        const size_t erased = values_.erase(full) + blobs_.erase(full);
        return erased > 0;
    }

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
        values_[namespace_ + ":" + key] = value;
        return sizeof(float);
    }

    size_t putULong(const char* key, uint32_t value) {
        if (failWrites_) return 0;
        values_[namespace_ + ":" + key] = value;
        return sizeof(uint32_t);
    }

    size_t getBytesLength(const char* key) const {
        auto it = blobs_.find(namespace_ + ":" + key);
        return it == blobs_.end() ? 0 : it->second.size();
    }

    size_t getBytes(const char* key, void* buf, size_t maxLen) const {
        if (!buf) return 0;
        auto it = blobs_.find(namespace_ + ":" + key);
        if (it == blobs_.end() || it->second.size() > maxLen) {
            return 0;
        }
        std::memcpy(buf, it->second.data(), it->second.size());
        return it->second.size();
    }

    size_t putBytes(const char* key, const void* value, size_t len) {
        if (failWrites_ || (!value && len > 0)) return 0;
        const auto* bytes = static_cast<const uint8_t*>(value);
        blobs_[namespace_ + ":" + key] = std::vector<uint8_t>(bytes, bytes + len);
        return len;
    }

private:
    std::string namespace_;
    static inline std::map<std::string, double> values_;
    static inline std::map<std::string, std::vector<uint8_t>> blobs_;
    static inline bool failWrites_ = false;
};
