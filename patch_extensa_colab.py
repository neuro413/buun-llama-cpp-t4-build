#!/usr/bin/env python3
"""
Patch dialectmaterial/extensa's src/core/io_uring_store.cpp so that when running inside
sandboxed Linux containers (such as Google Colab) where io_uring_setup is blocked by seccomp
(EPERM / ENOSYS / EACCES), IoUringStore::init() gracefully falls back to the built-in
pread() path (fallback_to_pread_ = true) instead of aborting startup!
"""
import pathlib
import sys


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: patch_extensa_colab.py <path/to/src/core/io_uring_store.cpp>")
        sys.exit(1)

    path = pathlib.Path(sys.argv[1])
    text = path.read_text(encoding="utf-8")

    if "falling back to pread() at init" in text:
        print(f"{path}: already patched, skipping.")
        return

    old_block = """    if (rc < 0) {
        delete ring_;
        ring_ = nullptr;
        err = std::string("io_uring_queue_init failed: ") + std::strerror(-rc);
        close();
        return false;
    }
    queue_depth_ = queue_depth;
    direct_io_ = actual_direct;
    pending_.resize(queue_depth_);
    completed_.assign(queue_depth_, 0u);"""

    new_block = """    if (rc < 0) {
        delete ring_;
        ring_ = nullptr;
        if (rc == -EPERM || rc == -ENOSYS || rc == -EACCES) {
            std::fprintf(stderr,
                         "[extensa] io_uring_queue_init unavailable (%s); falling back to pread() at init\\n",
                         std::strerror(-rc));
            queue_depth_ = queue_depth;
            direct_io_ = false;
            fallback_to_pread_ = true;
            ++pread_fallback_events_;
            return true;
        }
        err = std::string("io_uring_queue_init failed: ") + std::strerror(-rc);
        close();
        return false;
    }
    queue_depth_ = queue_depth;
    direct_io_ = actual_direct;
    pending_.resize(queue_depth_);
    completed_.assign(queue_depth_, 0u);"""

    assert old_block in text, f"Could not find io_uring_queue_init error block in {path}"
    text = text.replace(old_block, new_block, 1)
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"Successfully patched {path} for Colab seccomp io_uring -> pread fallback!")


if __name__ == "__main__":
    main()
