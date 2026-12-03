// GL_APPLE_object_purgeable (purgeable.mm).
#pragma once

namespace wmgl {

class ShareGroup;

// Makes the storage of objects made purgeable volatile (or empty) once the
// GPU work that uses it has completed; called at swap and by the
// extension's commands. A no-op when WMGL_ENABLE_PURGEABLE is off.
void applyPendingPurgeable(ShareGroup& share);

}  // namespace wmgl
