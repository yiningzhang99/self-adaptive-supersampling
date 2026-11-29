import os

# QRISP motion vectors are EXR files. OpenCV only reads EXR if this is set BEFORE cv2 is first
# imported (on Windows its DLL does not see later changes), so set it as early as possible.
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
