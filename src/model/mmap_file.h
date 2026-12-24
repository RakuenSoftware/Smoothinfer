#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "smoothinfer/status.h"

namespace si {

class MmapFile {
public:
    MmapFile() = default;
    ~MmapFile();

    MmapFile(const MmapFile&) = delete;
    MmapFile& operator=(const MmapFile&) = delete;
    MmapFile(MmapFile&& other) noexcept;
    MmapFile& operator=(MmapFile&& other) noexcept;

    static StatusOr<MmapFile> open(const std::string& path);

    const uint8_t* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    const std::string& path() const noexcept { return path_; }
    bool valid() const noexcept { return data_ != nullptr; }

private:
    void reset() noexcept;

    std::string path_;
    int fd_ = -1;
    const uint8_t* data_ = nullptr;
    std::size_t size_ = 0;
};

} // namespace si
