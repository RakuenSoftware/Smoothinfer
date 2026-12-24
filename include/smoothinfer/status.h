#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <variant>

namespace si {

enum class StatusCode : uint32_t {
    Ok = 0,
    InvalidArgument,
    NotFound,
    Unimplemented,
    OutOfMemory,
    DeviceError,
    IoError,
    Internal,
};

inline const char* status_code_name(StatusCode code) noexcept {
    switch (code) {
        case StatusCode::Ok: return "Ok";
        case StatusCode::InvalidArgument: return "InvalidArgument";
        case StatusCode::NotFound: return "NotFound";
        case StatusCode::Unimplemented: return "Unimplemented";
        case StatusCode::OutOfMemory: return "OutOfMemory";
        case StatusCode::DeviceError: return "DeviceError";
        case StatusCode::IoError: return "IoError";
        case StatusCode::Internal: return "Internal";
    }
    return "Unknown";
}

class Status {
public:
    Status() noexcept = default;
    Status(StatusCode code, std::string message)
        : code_(code), message_(std::move(message)) {}

    static Status ok() noexcept { return Status{}; }
    static Status invalid_argument(std::string msg) { return {StatusCode::InvalidArgument, std::move(msg)}; }
    static Status not_found(std::string msg) { return {StatusCode::NotFound, std::move(msg)}; }
    static Status unimplemented(std::string msg) { return {StatusCode::Unimplemented, std::move(msg)}; }
    static Status out_of_memory(std::string msg) { return {StatusCode::OutOfMemory, std::move(msg)}; }
    static Status device_error(std::string msg) { return {StatusCode::DeviceError, std::move(msg)}; }
    static Status io_error(std::string msg) { return {StatusCode::IoError, std::move(msg)}; }
    static Status internal(std::string msg) { return {StatusCode::Internal, std::move(msg)}; }

    bool is_ok() const noexcept { return code_ == StatusCode::Ok; }
    explicit operator bool() const noexcept { return is_ok(); }

    StatusCode code() const noexcept { return code_; }
    const std::string& message() const noexcept { return message_; }

    std::string to_string() const {
        if (is_ok()) return "Ok";
        std::string out = status_code_name(code_);
        if (!message_.empty()) {
            out += ": ";
            out += message_;
        }
        return out;
    }

private:
    StatusCode code_ = StatusCode::Ok;
    std::string message_;
};

template <typename T>
class StatusOr {
public:
    StatusOr(T value) : storage_(std::move(value)) {}
    StatusOr(Status status) : storage_(std::move(status)) {}

    bool is_ok() const noexcept { return std::holds_alternative<T>(storage_); }
    explicit operator bool() const noexcept { return is_ok(); }

    const Status& status() const noexcept {
        static const Status kOk = Status::ok();
        return is_ok() ? kOk : std::get<Status>(storage_);
    }

    T& value() & { return std::get<T>(storage_); }
    const T& value() const& { return std::get<T>(storage_); }
    T&& value() && { return std::get<T>(std::move(storage_)); }

    T* operator->() { return &value(); }
    const T* operator->() const { return &value(); }
    T& operator*() & { return value(); }
    const T& operator*() const& { return value(); }
    T&& operator*() && { return std::move(value()); }

private:
    std::variant<Status, T> storage_;
};

} // namespace si
