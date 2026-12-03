// ASTC recompression of generic compressed textures (astc.mm, WMGL_ENABLE_ASTC).
//
// A texture uploaded with a generic compressed internal format
// (GL_COMPRESSED_RGB, _RGBA, _SRGB, _SRGB_ALPHA) is stored uncompressed, as
// before, so it can be mip-mapped and copied into like any other. Once it has
// gone unchanged for a while it is read back, encoded to ASTC 4x4 on a worker
// thread (Apple's encoder, through ImageIO), and its storage swapped for the
// ASTC one: a quarter of the memory. Sampling reads the ASTC storage; any
// other use (uploads, rendering to it, copies, readback, mipmap generation)
// first decodes it back to its uncompressed format (astcBeforeUse).
#pragma once

namespace wmgl {

class Context;
class Texture;

// An upload to `tex` finished: a generic compressed 2D texture becomes a
// candidate for compression.
void astcNoteUpload(Context& ctx, Texture& tex);
// Before anything but sampling uses tex's storage: a compression in flight is
// dropped, and ASTC storage is decoded back to the images' format.
void astcBeforeUse(Context& ctx, Texture& tex);
// At swap: starts readbacks of textures that have been quiet long enough,
// hands finished readbacks to the encoder and swaps in encoded storage.
void astcProcess(Context& ctx);

}  // namespace wmgl
