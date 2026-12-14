from pathlib import Path


def process_video(file_path: str) -> dict:
    """
    Basic video-file registration and metadata extraction.

    This does not run motion tracking, CNN inference, or
    biological classification.
    """
    path = Path(file_path)

    result = {
        "status": "stored_analysis_pending",
        "filename": path.name,
        "file_size_bytes": path.stat().st_size,
        "message": (
            "Video stored. Frame extraction and model inference "
            "have not been run."
        ),
    }

    try:
        import cv2

        capture = cv2.VideoCapture(str(path))

        if not capture.isOpened():
            result["message"] = (
                "Video stored, but OpenCV could not open it."
            )
            return result

        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        capture.release()

        result["metadata"] = {
            "fps": fps if fps > 0 else None,
            "frame_count": (
                int(frame_count) if frame_count > 0 else None
            ),
            "width": width or None,
            "height": height or None,
            "duration_seconds": (
                frame_count / fps
                if fps > 0 and frame_count > 0
                else None
            ),
        }

    except ImportError:
        result["message"] += " OpenCV is not installed."

    except Exception as exc:
        result["message"] += f" Metadata extraction failed: {exc}"

    return result