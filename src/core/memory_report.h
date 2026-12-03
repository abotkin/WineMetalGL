// WINEMETALGL_MEMORY_REPORT=<seconds>: a periodic log of where the share
// group's memory goes (memory_report.mm). Instrumentation only.
#pragma once

namespace wmgl {

class Context;

// Called at swap by the context presenting; logs at most once per interval.
void memoryReport(Context& ctx);

}  // namespace wmgl
