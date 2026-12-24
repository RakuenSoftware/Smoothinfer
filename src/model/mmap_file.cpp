#include "model/mmap_file.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>

namespace si {

MmapFile::~MmapFile() { reset(); }

MmapFile::MmapFile(MmapFile&& other) noexcept
    : path_(std::move(other.path_)),
      fd_(other.fd_),
      data_(other.data_),
      size_(other.size_) {
    other.fd_ = -1;
    other.data_ = nullptr;
    other.size_ = 0;
}

MmapFile& MmapFile::operator=(MmapFile&& other) noexcept {
    if (this != &other) {
        reset();
        path_ = std::move(other.path_);
        fd_ = other.fd_;
        data_ = other.data_;
        size_ = other.size_;
        other.fd_ = -1;
        other.data_ = nullptr;
        other.size_ = 0;
    }
    return *this;
}

void MmapFile::reset() noexcept {
    if (data_ && size_ > 0) {
        ::munmap(const_cast<uint8_t*>(data_), size_);
    }
    if (fd_ >= 0) {
        ::close(fd_);
    }
    fd_ = -1;
    data_ = nullptr;
    size_ = 0;
}

StatusOr<MmapFile> MmapFile::open(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return Status::io_error("Failed to open '" + path + "': " + std::strerror(errno));
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        return Status::io_error("fstat failed for '" + path + "': " + std::strerror(errno));
    }

    if (st.st_size <= 0) {
        ::close(fd);
        return Status::invalid_argument("Empty file: " + path);
    }

    const std::size_t sz = static_cast<std::size_t>(st.st_size);
    void* ptr = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) {
        ::close(fd);
        return Status::io_error("mmap failed for '" + path + "': " + std::strerror(errno));
    }

    MmapFile f;
    f.path_ = path;
    f.fd_ = fd;
    f.data_ = static_cast<const uint8_t*>(ptr);
    f.size_ = sz;
    return f;
}

} // namespace si
