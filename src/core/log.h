#pragma once

#include <string_view>

namespace si {

enum class LogLevel : int {
    Error = 0,
    Warn = 1,
    Info = 2,
    Debug = 3,
};

void set_log_level(LogLevel level) noexcept;
LogLevel get_log_level() noexcept;
void log_message(LogLevel level, const char* file, int line, const char* fmt, ...);

} // namespace si

#define SI_LOG_ERROR(...) ::si::log_message(::si::LogLevel::Error, __FILE__, __LINE__, __VA_ARGS__)
#define SI_LOG_WARN(...)  ::si::log_message(::si::LogLevel::Warn,  __FILE__, __LINE__, __VA_ARGS__)
#define SI_LOG_INFO(...)  ::si::log_message(::si::LogLevel::Info,  __FILE__, __LINE__, __VA_ARGS__)
#define SI_LOG_DEBUG(...) ::si::log_message(::si::LogLevel::Debug, __FILE__, __LINE__, __VA_ARGS__)
